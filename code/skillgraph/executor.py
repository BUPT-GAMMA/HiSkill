import json
import math
import os
import re
from collections import Counter
from copy import deepcopy
from difflib import SequenceMatcher
from typing import Dict, Iterable, List, Optional, Tuple

import networkx as nx

from .atomic_extractor import (
    canonicalize_action_string,
    infer_webshop_task_type,
    parse_alfworld_goal,
    parse_scienceworld_action,
    parse_scienceworld_goal,
    parse_webshop_goal,
)
from .llm_api import OpenAILLM
from .planner import compose_plan_from_retrieval
from .retrieval import (
    infer_webshop_page_stage_from_observation,
    lexical_overlap,
    retrieve_relevant_nodes,
    retrieve_relevant_nodes_scienceworld,
    retrieve_relevant_nodes_webshop,
)
from .skill_graph import _atomic_state_predicates, edge_attr, edge_has_type


def _resolve_placeholder(value: str, task_context: Dict[str, str], skill_arg_candidates: Dict[str, List[str]] = None, arg_key: str = "") -> str:
    if value.startswith("{") and value.endswith("}"):
        key = value[1:-1]
        resolved = task_context.get(key, "")
        if key.endswith("_tool"):
            if resolved:
                return resolved
            if skill_arg_candidates:
                candidates = skill_arg_candidates.get(key, [])
                if candidates:
                    return candidates[0]
            return ""
        if key == "source_receptacle" and skill_arg_candidates:
            source_by_object = skill_arg_candidates.get("source_by_object", {})
            target_object = task_context.get("target_object", "")
            if target_object in source_by_object:
                candidates = source_by_object[target_object]
                if candidates:
                    return candidates[0]
        if not resolved and skill_arg_candidates:
            if key == "source_receptacle" and arg_key == "location":
                candidates = skill_arg_candidates.get("source", [])
                if candidates:
                    return candidates[0]
        if not resolved and skill_arg_candidates:
            candidates = skill_arg_candidates.get(arg_key, [])
            if candidates:
                return candidates[0]
        return resolved
    return value


def _infer_graph_slot_from_atomic(atomic_node: Dict, slot_key: str, arg_key: str) -> str:
    """Bind an unresolved placeholder from the atomic node's own graph example."""
    raw_action = canonicalize_action_string(str(atomic_node.get("raw_action", "") or ""))
    action_type = str(atomic_node.get("action_type", "") or "")
    if not raw_action or not slot_key:
        return ""
    if slot_key.endswith("_tool"):
        if arg_key == "tool" and action_type in {"heat", "cool", "clean"} and " with " in raw_action:
            return raw_action.split(" with ", 1)[1].strip()
        if arg_key in {"location", "receptacle"}:
            if raw_action.startswith("go to "):
                return raw_action[len("go to "):].strip()
            if raw_action.startswith("open "):
                return raw_action[len("open "):].strip()
            if raw_action.startswith("close "):
                return raw_action[len("close "):].strip()
    return ""


def _canonical_admissible_actions(admissible_actions: List[str]) -> Dict[str, str]:
    mapping = {}
    for action in admissible_actions:
        mapping[action] = canonicalize_action_string(action)
    return mapping


def _parse_admissible_actions(admissible_actions: List[str]) -> List[Dict[str, str]]:
    parsed = []
    for action in admissible_actions:
        lowered = action.lower()
        item = {"raw": action, "canonical": canonicalize_action_string(action), "action_type": lowered.split(" ")[0], "object": "", "location": "", "source": "", "destination": "", "tool": ""}
        if lowered.startswith("go to "):
            item["action_type"] = "go_to"
            item["location"] = canonicalize_action_string(lowered[len("go to "):])
        elif lowered.startswith("open "):
            item["action_type"] = "open"
            item["location"] = canonicalize_action_string(lowered[len("open "):])
        elif lowered.startswith("close "):
            item["action_type"] = "close"
            item["location"] = canonicalize_action_string(lowered[len("close "):])
        elif lowered.startswith("take ") and " from " in lowered:
            item["action_type"] = "take"
            obj, src = lowered[len("take "):].split(" from ", 1)
            item["object"] = canonicalize_action_string(obj)
            item["source"] = canonicalize_action_string(src)
        elif lowered.startswith("move ") and " to " in lowered:
            item["action_type"] = "move"
            obj, dst = lowered[len("move "):].split(" to ", 1)
            item["object"] = canonicalize_action_string(obj)
            item["destination"] = canonicalize_action_string(dst)
        elif lowered.startswith("use "):
            item["action_type"] = "use"
            item["object"] = canonicalize_action_string(lowered[len("use "):])
        elif lowered.startswith("heat ") and " with " in lowered:
            item["action_type"] = "heat"
            obj, tool = lowered[len("heat "):].split(" with ", 1)
            item["object"] = canonicalize_action_string(obj)
            item["tool"] = canonicalize_action_string(tool)
        elif lowered.startswith("cool ") and " with " in lowered:
            item["action_type"] = "cool"
            obj, tool = lowered[len("cool "):].split(" with ", 1)
            item["object"] = canonicalize_action_string(obj)
            item["tool"] = canonicalize_action_string(tool)
        elif lowered.startswith("clean ") and " with " in lowered:
            item["action_type"] = "clean"
            obj, tool = lowered[len("clean "):].split(" with ", 1)
            item["object"] = canonicalize_action_string(obj)
            item["tool"] = canonicalize_action_string(tool)
        elif lowered.startswith("examine "):
            item["action_type"] = "examine"
            item["object"] = canonicalize_action_string(lowered[len("examine "):])
        parsed.append(item)
    return parsed


def _parsed_action_slots(parsed_action: Dict[str, str]) -> Dict[str, str]:
    return {
        key: value
        for key, value in parsed_action.items()
        if key not in {"raw", "canonical", "action_type"} and value
    }


def _parsed_slot_tokens(parsed_action: Dict[str, str]) -> List[str]:
    tokens: List[str] = []
    for value in _parsed_action_slots(parsed_action).values():
        tokens.extend(token for token in canonicalize_action_string(value).split() if token)
    return tokens


def _similarity(left: str, right: str) -> float:
    return SequenceMatcher(None, left, right).ratio()


def _flatten_text_values(value) -> List[str]:
    if isinstance(value, dict):
        outputs: List[str] = []
        for nested in value.values():
            outputs.extend(_flatten_text_values(nested))
        return outputs
    if isinstance(value, (list, tuple, set)):
        outputs: List[str] = []
        for nested in value:
            outputs.extend(_flatten_text_values(nested))
        return outputs
    if value is None:
        return []
    return [str(value)]


def _is_webshop_product_click(action: str) -> bool:
    lowered = (action or "").strip().lower()
    return bool(re.fullmatch(r"click\[b[0-9a-z]{9}\]", lowered))


def _normalize_webshop_option(value: str) -> str:
    lowered = (value or "").strip().lower()
    lowered = lowered.replace("-", " ")
    lowered = re.sub(r"[^a-z0-9\s\.x]", " ", lowered)
    lowered = re.sub(r"\s+", " ", lowered).strip()
    return lowered


def _compact_webshop_option(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", _normalize_webshop_option(value))


def _webshop_option_exact_match(left: str, right: str) -> bool:
    left_norm = _normalize_webshop_option(left)
    right_norm = _normalize_webshop_option(right)
    if not left_norm or not right_norm:
        return False
    if left_norm == right_norm:
        return True
    left_compact = _compact_webshop_option(left_norm)
    right_compact = _compact_webshop_option(right_norm)
    return bool(left_compact and left_compact == right_compact)


def _instantiate_query_template(query: str, task_context: Dict[str, str]) -> str:
    text = str(query or "")
    replacements = {
        "{query}": canonicalize_action_string(task_context.get("query", "")),
        "{product_phrase}": canonicalize_action_string(task_context.get("product_phrase", "")),
        "{color_constraint}": canonicalize_action_string(task_context.get("color", "")),
        "{size_constraint}": canonicalize_action_string(task_context.get("size", "")),
        "{price_constraint}": canonicalize_action_string(task_context.get("price_upper", "")),
        "color_constraint": canonicalize_action_string(task_context.get("color", "")),
        "size_constraint": canonicalize_action_string(task_context.get("size", "")),
        "price_constraint": canonicalize_action_string(task_context.get("price_upper", "")),
    }
    for source, target in replacements.items():
        if target:
            text = text.replace(source, target)
        else:
            text = text.replace(source, " ")
    return canonicalize_action_string(text)


def _variant_alpha_stem(value: str) -> str:
    parts = re.findall(r"[a-z]+", _normalize_webshop_option(value))
    if not parts:
        return ""
    return max(parts, key=len)


def _light_token_stem(token: str) -> str:
    token = canonicalize_action_string(token)
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith("s") and len(token) > 3:
        return token[:-1]
    return token


def _catalog_option_values(customization_options: Dict) -> Dict[str, List[str]]:
    outputs = {"size": [], "color": [], "all": {}}
    if not isinstance(customization_options, dict):
        return outputs
    for raw_key, values in customization_options.items():
        key = canonicalize_action_string(str(raw_key))
        normalized_values: List[str] = []
        if isinstance(values, list):
            for item in values:
                if not isinstance(item, dict):
                    continue
                value = str(item.get("value", "")).strip()
                if value:
                    normalized_values.append(value)
        if normalized_values:
            outputs["all"][key] = normalized_values
        if key in {"size", "color"}:
            outputs[key].extend(normalized_values)
    return outputs


def _raw_location_name(item: Dict[str, str]) -> str:
    if item["action_type"] == "go_to":
        return item["raw"][len("go to "):].strip().lower()
    if item["action_type"] in {"open", "close"}:
        return item["raw"].split(" ", 1)[1].strip().lower()
    return ""


def _raw_move_destination_name(item: Dict[str, str]) -> str:
    if item["action_type"] == "move" and " to " in item["raw"].lower():
        return item["raw"].rsplit(" to ", 1)[1].strip().lower()
    return ""


def _strip_instance_suffix(text: str) -> str:
    normalized = canonicalize_action_string(text)
    if not normalized:
        return ""
    normalized = re.sub(r"\b\d+\b", " ", normalized)
    return re.sub(r"\s+", " ", normalized).strip()


def _has_instance_suffix(text: str) -> bool:
    return bool(re.search(r"\b\d+\b", canonicalize_action_string(text)))


def _alfworld_slot_matches(expected: str, actual: str) -> bool:
    expected_norm = canonicalize_action_string(expected)
    actual_norm = canonicalize_action_string(actual)
    if not expected_norm:
        return True
    if not actual_norm:
        return False
    if expected_norm == actual_norm:
        return True
    if _has_instance_suffix(expected_norm):
        return expected_norm in actual_norm
    expected_base = _strip_instance_suffix(expected_norm)
    actual_base = _strip_instance_suffix(actual_norm)
    if expected_base and expected_base == actual_base:
        return True
    if expected_norm in actual_norm or (expected_base and expected_base in actual_norm):
        return True
    return False


def _extract_selected_skill_ids_from_response(
    response: str,
    ambiguous_candidates: List[Dict],
    max_ids: Optional[int] = None,
    min_confidence: float = 0.7,
    max_first_rank: int = 3,
) -> List[str]:
    response_lower = response.lower()
    confidence = 0.0
    try:
        json_start = response.find("{")
        json_end = response.rfind("}") + 1
        payload = json.loads(response[json_start:json_end]) if json_start >= 0 and json_end > json_start else {}
        raw_ids = payload.get("selected_skill_ids", []) or []
        confidence = float(payload.get("confidence", 0.0) or 0.0)
        if isinstance(raw_ids, str):
            raw_ids = [raw_ids]
        selected_skill_ids = [skill_id for skill_id in raw_ids if isinstance(skill_id, str)]
    except Exception:
        selected_skill_ids = []

    if not selected_skill_ids:
        selected_skill_ids = []
        for skill in ambiguous_candidates:
            skill_id = skill["node_id"].lower()
            if skill_id in response_lower and skill["node_id"] not in selected_skill_ids:
                selected_skill_ids.append(skill["node_id"])

    valid_ids = {skill["node_id"] for skill in ambiguous_candidates}
    selected_skill_ids = [skill_id for skill_id in selected_skill_ids if skill_id in valid_ids]
    if max_ids is not None:
        selected_skill_ids = selected_skill_ids[:max_ids]
    if confidence < min_confidence:
        selected_skill_ids = []
    if selected_skill_ids:
        first_selected = next((skill for skill in ambiguous_candidates if skill["node_id"] == selected_skill_ids[0]), None)
        if first_selected is not None and int(first_selected.get("retrieval_rank", 999)) > max_first_rank:
            selected_skill_ids = []
    return selected_skill_ids


def _build_alfworld_rerank_prompt(
    task_description: str,
    state_summary: str,
    default_primary_id: str,
    candidate_lines: List[str],
) -> str:
    return (
        "You are selecting the active skill node for HiSkill execution on an ALFWorld task.\n"
        "Choose only skill_id values from the provided candidate skill nodes; do not create new skill nodes.\n"
        "For initial selection, rerank only the provided top skill candidates.\n"
        "If the current skill is finished, prefer candidates connected by can_follow or compatible_with.\n"
        "If execution is stuck or repeatedly fails, prefer candidates connected by recovers_with.\n"
        "You may return at most 2 skill_id values because this implementation keeps the first two active skill slots.\n"
        "Prefer keeping the default top skill unless the task state and observation clearly support another candidate.\n"
        "If the default ranking already looks best, return an empty selected_skill_ids list.\n"
        "Return valid JSON only with keys: selected_skill_ids, confidence, reason.\n\n"
        f"Task: {task_description}\n"
        f"Current observation and task state:\n{state_summary}\n\n"
        f"Active skill: {default_primary_id or 'none'}\n\n"
        "Candidate skill nodes:\n"
        + "\n".join(candidate_lines)
    )


def _build_webshop_rerank_prompt(
    task_description: str,
    current_stage: str,
    current_observation: str,
    candidate_lines: List[str],
) -> str:
    return (
        "You are selecting the active skill node for HiSkill execution on a WebShop task.\n"
        "Choose only skill_id values from the provided candidate skill nodes; do not create new skill nodes.\n"
        "For initial selection, rerank only the provided top skill candidates.\n"
        "If the current skill is finished, prefer candidates connected by can_follow or compatible_with when such evidence is present.\n"
        "If execution is stuck or repeatedly fails, prefer candidates connected by recovers_with when such evidence is present.\n"
        "You may return at most 2 skill_id values because this implementation keeps the first two active skill slots.\n"
        "Choose skill_id values only if the current page state really suggests the default graph ranking should change.\n"
        "If the default ranking already looks best, return an empty selected_skill_ids list.\n"
        "Return valid JSON only with keys: selected_skill_ids, confidence, reason.\n\n"
        f"Task: {task_description}\n"
        f"Current page stage: {current_stage}\n"
        f"Current observation:\n{current_observation[:1600]}\n\n"
        "Candidate skill nodes:\n"
        + "\n".join(candidate_lines)
    )


class GroundedActionMixin:
    GROUNDED_MODES = {
        "continue_skill",
        "execute_atomic",
        "insert_support",
        "switch_recovery",
        "fallback",
    }

    @staticmethod
    def _normalize_grounded_llm_policy(policy: str) -> str:
        policy = (policy or "auto").strip().lower()
        aliases = {
            "": "auto",
            "always": "llm",
            "force": "llm",
            "force_llm": "llm",
            "graph": "auto",
            "graph_direct": "direct",
            "none": "direct",
        }
        policy = aliases.get(policy, policy)
        return policy if policy in {"auto", "llm", "strict", "direct"} else "auto"

    def _grounded_llm_policy(self) -> str:
        return self._normalize_grounded_llm_policy(
            getattr(self, "grounded_llm_policy", "")
            or os.environ.get("SKILLGRAPH_GROUNDED_LLM_POLICY", "auto")
        )

    @staticmethod
    def _grounded_json_payload(response: str) -> Dict:
        try:
            start = response.find("{")
            end = response.rfind("}") + 1
            if start >= 0 and end > start:
                payload = json.loads(response[start:end])
                return payload if isinstance(payload, dict) else {}
        except Exception:
            return {}
        return {}

    def _grounded_text_payload(
        self,
        response: str,
        candidate_items: List[Dict],
        valid_actions: Optional[List[str]] = None,
    ) -> Dict:
        text = str(response or "").strip()
        if not text:
            return {}
        index_match = re.fullmatch(r"(?:candidate[_\s-]*)?(\d+)", text.strip(), flags=re.IGNORECASE)
        if index_match:
            try:
                candidate_index = int(index_match.group(1))
            except Exception:
                candidate_index = 0
            if 1 <= candidate_index <= len(candidate_items):
                selected = candidate_items[candidate_index - 1]
                return {
                    "mode": selected.get("mode", "execute_atomic"),
                    "candidate_index": candidate_index,
                    "grounded_action": selected.get("action", ""),
                    "reason": text[:240],
                    "confidence": 0.0,
                }
        first_line_match = re.match(r"^\s*(?:choice\s*)?(\d+)\b", text, flags=re.IGNORECASE)
        if first_line_match:
            try:
                candidate_index = int(first_line_match.group(1))
            except Exception:
                candidate_index = 0
            if 1 <= candidate_index <= len(candidate_items):
                selected = candidate_items[candidate_index - 1]
                return {
                    "mode": selected.get("mode", "execute_atomic"),
                    "candidate_index": candidate_index,
                    "grounded_action": selected.get("action", ""),
                    "reason": text[:240],
                    "confidence": 0.0,
                }

        def normalize_mode(raw_mode: str) -> str:
            mode = str(raw_mode or "").strip().lower().replace(" ", "_")
            if mode in self.GROUNDED_MODES:
                return mode
            if mode.startswith("execute"):
                return "execute_atomic"
            if mode.startswith("continue"):
                return "continue_skill"
            if mode.startswith("insert") or mode.startswith("support"):
                return "insert_support"
            if mode.startswith("switch") or mode.startswith("recover"):
                return "switch_recovery"
            if mode.startswith("fallback"):
                return "fallback"
            return ""

        for raw_line in text.splitlines():
            line = raw_line.strip().strip("`")
            if not line:
                continue
            parts = [part.strip() for part in line.split("|")]
            parsed_mode = normalize_mode(parts[0]) if parts else ""
            if parsed_mode:
                try:
                    candidate_index = int(parts[1]) if len(parts) >= 2 and parts[1] else 0
                except Exception:
                    candidate_index = 0
                grounded_action = parts[2] if len(parts) >= 3 else ""
                if not grounded_action:
                    if 1 <= candidate_index <= len(candidate_items):
                        grounded_action = candidate_items[candidate_index - 1].get("action", "")
                if not grounded_action:
                    return {}
                return {
                    "mode": parsed_mode,
                    "candidate_index": candidate_index,
                    "grounded_action": grounded_action,
                    "reason": text[:240],
                    "confidence": 0.0,
                }
        lowered = text.lower()
        mode = ""
        for candidate_mode in self.GROUNDED_MODES:
            if candidate_mode in lowered or candidate_mode.replace("_", " ") in lowered:
                mode = candidate_mode
                break
        if not mode:
            mode = normalize_mode(text.split("|", 1)[0].splitlines()[0] if text.splitlines() else text)
        candidate_index = 0
        candidate_match = re.search(r"candidate(?:_index)?\s*[:=]\s*(\d+)", text, flags=re.IGNORECASE)
        if candidate_match:
            try:
                candidate_index = int(candidate_match.group(1))
            except Exception:
                candidate_index = 0
        action = ""
        action_patterns = [
            r"grounded_action\s*[:=]\s*`?([^`\n]+)",
            r"action\s*[:=]\s*`?([^`\n]+)",
            r"grounded action\s+is\s+`?([^`\n.]+)",
        ]
        for pattern in action_patterns:
            match = re.search(pattern, text, flags=re.IGNORECASE)
            if match:
                action = match.group(1).strip().strip('"').strip("'").strip()
                break
        if not action:
            for item in candidate_items:
                candidate_action = item.get("action", "")
                if candidate_action and candidate_action.lower() in lowered:
                    action = candidate_action
                    break
        if not action:
            for valid_action in valid_actions or []:
                if valid_action and valid_action.lower() in lowered:
                    action = valid_action
                    break
        if not action and mode and 1 <= candidate_index <= len(candidate_items):
            action = candidate_items[candidate_index - 1].get("action", "")
        if not action:
            return {}
        return {
            "mode": mode or "fallback",
            "candidate_index": candidate_index,
            "grounded_action": action,
            "reason": text[:240],
            "confidence": 0.0,
        }

    @staticmethod
    def _grounded_action_key(action: str) -> str:
        return str(action or "").strip().lower()

    @staticmethod
    def _grounded_action_alias_keys(action: str) -> set[str]:
        raw = str(action or "").strip().lower()
        canonical = canonicalize_action_string(raw)
        keys = {raw, canonical}
        normalized = canonical.replace(" in/on ", " to ").replace(" onto ", " to ")
        normalized = re.sub(r"\bgo_to\b", "go to", normalized)
        normalized = re.sub(r"\bpick up\b", "take", normalized)
        normalized = re.sub(r"\s+", " ", normalized).strip()
        if normalized:
            keys.add(normalized)
        if normalized.startswith("put "):
            for separator in (" in ", " on ", " to "):
                if separator in normalized:
                    obj, dest = normalized[len("put "):].split(separator, 1)
                    keys.add(f"move {obj.strip()} to {dest.strip()}")
                    break
        if normalized.startswith("move ") and " to " in normalized:
            obj, dest = normalized[len("move "):].split(" to ", 1)
            keys.add(f"put {obj.strip()} in {dest.strip()}")
            keys.add(f"put {obj.strip()} on {dest.strip()}")
        return {key for key in keys if key}

    def _grounded_candidate_items(self, candidates: List, max_actions: int = 24) -> List[Dict]:
        outputs: List[Dict] = []
        seen = set()
        for candidate in candidates or []:
            if isinstance(candidate, str):
                item = {"action": candidate, "mode": "fallback", "reason": "candidate"}
            elif isinstance(candidate, dict):
                item = dict(candidate)
            else:
                continue
            action = str(item.get("action", "") or "").strip()
            if not action:
                continue
            key = self._grounded_action_key(action)
            if key in seen:
                continue
            seen.add(key)
            item["action"] = action
            outputs.append(item)
            if len(outputs) >= max_actions:
                break
        return outputs

    def _grounded_match_action(self, action: str, candidate_items: List[Dict], valid_actions: Optional[List[str]] = None) -> Optional[str]:
        if not action:
            return None
        action_key = self._grounded_action_key(action)
        action_aliases = self._grounded_action_alias_keys(action)
        for item in candidate_items:
            item_action = item.get("action", "")
            if self._grounded_action_key(item_action) == action_key or action_aliases & self._grounded_action_alias_keys(item_action):
                return item["action"]
        for valid_action in valid_actions or []:
            if self._grounded_action_key(valid_action) == action_key or action_aliases & self._grounded_action_alias_keys(valid_action):
                return valid_action
        action_canon = canonicalize_action_string(action)
        for item in candidate_items:
            if canonicalize_action_string(item.get("action", "")) == action_canon:
                return item["action"]
        for valid_action in valid_actions or []:
            if canonicalize_action_string(valid_action) == action_canon:
                return valid_action
        return None

    def _grounded_action_is_valid(self, action: str, valid_actions: Optional[List[str]] = None) -> bool:
        if not action:
            return False
        if not valid_actions:
            return True
        action_key = self._grounded_action_key(action)
        if any(self._grounded_action_key(valid_action) == action_key for valid_action in valid_actions):
            return True
        action_canon = canonicalize_action_string(action)
        return any(canonicalize_action_string(valid_action) == action_canon for valid_action in valid_actions)

    def _grounded_node_summary(self, node_id: str) -> str:
        if not node_id or node_id not in self.graph.nodes:
            return "none"
        node = self.graph.nodes[node_id]
        if node.get("node_type") == "atomic":
            parts = [
                f"id={node_id}",
                f"type=atomic",
                f"action_type={node.get('action_type', '')}",
                f"normalized_action={node.get('normalized_action', '')}",
                f"prestates={node.get('prestates', [])}",
                f"poststates={node.get('poststates', [])}",
            ]
            return " | ".join(parts)
        core_actions = []
        for op_id in node.get("core_ops", [])[:5]:
            if op_id in self.graph.nodes:
                atomic = self.graph.nodes[op_id]
                core_actions.append(atomic.get("raw_action") or atomic.get("normalized_action") or op_id)
        parts = [
            f"id={node_id}",
            f"type=skill",
            f"name={node.get('title') or node.get('name', '')}",
            f"description={node.get('description', '')[:240]}",
            f"prestates={node.get('prestates', [])}",
            f"poststates={node.get('poststates', [])}",
            f"core_actions={core_actions}",
            f"failure_modes={(node.get('failure_modes', []) or [])[:2]}",
        ]
        return " | ".join(parts)

    def _grounded_edge_summaries(self, node_ids: List[str], limit: int = 18) -> List[str]:
        lines: List[str] = []
        seen = set()
        for node_id in node_ids:
            if not node_id or node_id not in self.graph:
                continue
            for _, dst, edge_data in self.graph.out_edges(node_id, data=True):
                for edge_type in edge_data.get("edge_types") or [edge_data.get("edge_type")]:
                    if edge_type not in {"decomposes_to", "can_follow", "supports", "recovers_with", "compatible_with"}:
                        continue
                    key = (node_id, edge_type, dst)
                    if key in seen:
                        continue
                    seen.add(key)
                    confidence = edge_attr(edge_data, edge_type, "confidence", "")
                    count = edge_attr(edge_data, edge_type, "count", "")
                    lines.append(f"{node_id} -[{edge_type}, conf={confidence}, count={count}]-> {dst}")
                    if len(lines) >= limit:
                        return lines
        return lines

    def _grounded_plan_skill_ids(self, plan_state: Dict, limit: int = 4) -> List[str]:
        skill_ids = []
        for item in plan_state.get("plan", []) or []:
            if item.get("type") == "skill" and item.get("id") in self.graph.nodes and item.get("id") not in skill_ids:
                skill_ids.append(item["id"])
            if len(skill_ids) >= limit:
                break
        return skill_ids

    def _grounded_subgraph_node_ids(
        self,
        ledger: Dict,
        candidate_items: List[Dict],
        active_skill_id: str = "",
        active_atomic_id: str = "",
        limit: int = 28,
    ) -> List[str]:
        node_ids: List[str] = []
        for node_id in [active_skill_id, active_atomic_id]:
            if node_id and node_id in self.graph.nodes and node_id not in node_ids:
                node_ids.append(node_id)
        for node_id in ledger.get("subgraph_node_ids", []) or []:
            if node_id and node_id in self.graph.nodes and node_id not in node_ids:
                node_ids.append(node_id)
            if len(node_ids) >= limit:
                return node_ids
        for node_id in self._grounded_plan_skill_ids(ledger, limit=limit):
            if node_id not in node_ids:
                node_ids.append(node_id)
        for item in candidate_items:
            for field in ("node_id", "source_skill", "target_skill", "target_atomic_op"):
                node_id = str(item.get(field, "") or "")
                if node_id and node_id in self.graph.nodes and node_id not in node_ids:
                    node_ids.append(node_id)
                if len(node_ids) >= limit:
                    return node_ids
        return node_ids[:limit]

    @staticmethod
    def _grounded_compact_ledger(ledger: Dict) -> Dict:
        compact_keys = [
            "task_type",
            "task_context",
            "cursor",
            "step_count",
            "current_location_raw",
            "holding_target",
            "used_toggle",
            "toggle_step",
            "target_acquired_step",
            "processed_count",
            "delivered_count",
            "selected_target_location_raw",
        ]
        compact = {key: ledger.get(key) for key in compact_keys if key in ledger}
        for key in ("recent_actions", "recent_decisions", "visited_sources", "visited_locations_raw", "opened_receptacles_raw"):
            values = ledger.get(key, []) or []
            if values:
                compact[key] = values[-5:]
        for key in ("search_history", "selected_options", "visited_products", "visited_navigation", "rejected_titles"):
            values = ledger.get(key, []) or []
            if values:
                compact[key] = values[-6:]
        for key in ("selected_skill_ids", "retrieved_skill_ids", "retrieved_atomic_ops"):
            values = ledger.get(key, []) or []
            if values:
                compact[key] = values[:6]
        slot_locations = ledger.get("visible_slot_locations", {}) or {}
        if slot_locations:
            compact["visible_slot_locations"] = {
                slot: dict(list((locations or {}).items())[:3])
                for slot, locations in slot_locations.items()
            }
        known_sources = ledger.get("known_target_sources", {}) or {}
        if known_sources:
            compact["known_target_sources"] = dict(list(known_sources.items())[:5])
        return compact

    def _grounded_ledger_edge_summaries(self, ledger: Dict, node_ids: List[str], limit: int = 24) -> List[str]:
        node_set = set(node_ids)
        lines: List[str] = []
        seen = set()
        for edge in ledger.get("subgraph_edges", []) or []:
            if not isinstance(edge, dict):
                continue
            src = str(edge.get("source") or edge.get("src") or edge.get("u") or "")
            dst = str(edge.get("target") or edge.get("dst") or edge.get("v") or "")
            edge_types = edge.get("edge_types") or [edge.get("edge_type")]
            for edge_type in edge_types:
                if edge_type not in {"decomposes_to", "can_follow", "supports", "recovers_with", "compatible_with"}:
                    continue
                if src not in node_set or dst not in node_set:
                    continue
                key = (src, edge_type, dst)
                if key in seen:
                    continue
                seen.add(key)
                confidence = edge.get(f"{edge_type}_confidence", edge.get("confidence", ""))
                count = edge.get(f"{edge_type}_count", edge.get("count", ""))
                lines.append(f"{src} -[{edge_type}, conf={confidence}, count={count}]-> {dst}")
                if len(lines) >= limit:
                    return lines
        graph_lines = self._grounded_edge_summaries(node_ids, limit=max(0, limit - len(lines)))
        for line in graph_lines:
            if line not in lines:
                lines.append(line)
            if len(lines) >= limit:
                break
        return lines

    def _grounded_recent_stuck(self, ledger: Dict, window: int = 4) -> bool:
        actions = [str(action).strip().lower() for action in ledger.get("recent_actions", [])[-window:] if str(action).strip()]
        observations = [str(obs).strip().lower()[:500] for obs in ledger.get("recent_observations", [])[-window:] if str(obs).strip()]
        if len(actions) >= 3 and len(set(actions[-3:])) <= 1:
            return True
        if len(actions) >= 4 and len(set(actions[-4:])) <= 2:
            return True
        if len(observations) >= 3 and len(set(observations[-3:])) <= 1:
            return True
        latest_obs = observations[-1] if observations else ""
        failure_markers = [
            "nothing happens",
            "can't",
            "cannot",
            "not possible",
            "invalid",
            "you don't see",
            "no known action",
            "ambiguous",
            "there is no",
        ]
        return any(marker in latest_obs for marker in failure_markers)

    @staticmethod
    def _grounded_state_match_ratio(required_states: List[str], current_states: set[str]) -> float:
        required = {state for state in required_states or [] if state}
        if not required:
            return 1.0
        return len(required & current_states) / max(1, len(required))

    def _grounded_subgraph_neighbors(
        self,
        ledger: Dict,
        node_id: str,
        edge_type: str,
        direction: str = "out",
        node_type: Optional[str] = None,
        limit: int = 8,
    ) -> List[Dict]:
        if not node_id or node_id not in self.graph or not edge_type:
            return []
        allowed_nodes = {node for node in ledger.get("subgraph_node_ids", []) or [] if node in self.graph.nodes}
        rows: List[Dict] = []
        seen = set()
        for edge in ledger.get("subgraph_edges", []) or []:
            if not isinstance(edge, dict):
                continue
            src = str(edge.get("source") or edge.get("src") or edge.get("u") or "")
            dst = str(edge.get("target") or edge.get("dst") or edge.get("v") or "")
            edge_types = edge.get("edge_types") or [edge.get("edge_type")]
            if edge_type not in edge_types:
                continue
            if direction == "out" and src != node_id:
                continue
            if direction == "in" and dst != node_id:
                continue
            neighbor_id = dst if direction == "out" else src
            if neighbor_id in seen or neighbor_id not in self.graph.nodes:
                continue
            if allowed_nodes and neighbor_id not in allowed_nodes:
                continue
            neighbor = self.graph.nodes[neighbor_id]
            if node_type and neighbor.get("node_type") != node_type:
                continue
            attrs = (edge.get("edge_attrs_by_type") or {}).get(edge_type, {})
            rows.append(
                neighbor
                | {
                    "node_id": neighbor_id,
                    "edge_type": edge_type,
                    "edge_confidence": float(attrs.get("confidence", edge.get("confidence", 0.0)) or 0.0),
                    "edge_count": int(attrs.get("count", edge.get("count", 0)) or 0),
                }
            )
            seen.add(neighbor_id)
        if not rows:
            iterator = self.graph.out_edges(node_id, data=True) if direction == "out" else self.graph.in_edges(node_id, data=True)
            for src, dst, edge_data in iterator:
                if not edge_has_type(edge_data, edge_type):
                    continue
                neighbor_id = dst if direction == "out" else src
                if neighbor_id in seen or neighbor_id not in self.graph.nodes:
                    continue
                if allowed_nodes and neighbor_id not in allowed_nodes:
                    continue
                neighbor = self.graph.nodes[neighbor_id]
                if node_type and neighbor.get("node_type") != node_type:
                    continue
                rows.append(
                    neighbor
                    | {
                        "node_id": neighbor_id,
                        "edge_type": edge_type,
                        "edge_confidence": float(edge_attr(edge_data, edge_type, "confidence", 0.0) or 0.0),
                        "edge_count": int(edge_attr(edge_data, edge_type, "count", 0) or 0),
                    }
                )
                seen.add(neighbor_id)
        rows.sort(key=lambda item: (-item.get("edge_confidence", 0.0), -item.get("edge_count", 0), item.get("node_id", "")))
        return rows[:limit]

    @staticmethod
    def _non_core_support_ops(skill_node: Dict) -> List[str]:
        core_ops = set(skill_node.get("core_ops", []) or [])
        outputs: List[str] = []
        for op_id in skill_node.get("support_ops", []) or []:
            if op_id in core_ops or op_id in outputs:
                continue
            outputs.append(op_id)
        return outputs

    def _grounded_candidate_fallback(
        self,
        candidates: List[Dict],
        valid_actions: Optional[List[str]] = None,
        default_action: str = "",
    ) -> Dict:
        candidate_items = self._grounded_candidate_items(candidates)
        valid_keys = {self._grounded_action_key(action) for action in valid_actions or []}
        mode_priority = {
            "continue_skill": 0,
            "insert_support": 1,
            "switch_recovery": 2,
            "execute_atomic": 3,
            "fallback": 4,
        }
        ordered = sorted(
            enumerate(candidate_items),
            key=lambda item: (mode_priority.get(item[1].get("mode", "fallback"), 4), item[0]),
        )
        for _, item in ordered:
            action = item.get("action", "")
            mode = item.get("mode", "fallback")
            if mode == "execute_atomic" and not (item.get("node_id") or item.get("source_skill") or item.get("edge_type")):
                continue
            if valid_keys and self._grounded_action_key(action) not in valid_keys:
                continue
            return {
                "action": action,
                "decision_type": "grounded_candidate_fallback",
                "candidate": item.get("candidate"),
                "target_skill": item.get("source_skill", ""),
                "target_atomic_op": item.get("node_id", ""),
                "grounded_mode": item.get("mode", "fallback"),
                "grounded_reason": "LLM did not return a valid grounded action; selected highest-priority graph candidate.",
                "grounded_confidence": 0.0,
                "grounded_candidate": item,
            }
        return {
            "action": default_action or (valid_actions[0] if valid_actions else "look"),
            "decision_type": "grounded_candidate_fallback",
            "candidate": None,
            "grounded_mode": "fallback",
            "grounded_reason": "No graph candidate was directly valid.",
            "grounded_confidence": 0.0,
            "grounded_candidate": {},
        }

    def _grounded_direct_decision(
        self,
        candidate_items: List[Dict],
        valid_actions: Optional[List[str]] = None,
        ledger: Optional[Dict] = None,
    ) -> Optional[Dict]:
        policy = self._grounded_llm_policy()
        if policy in {"strict", "llm"}:
            return None
        if not candidate_items:
            return None
        ledger = ledger or {}
        valid_keys = {self._grounded_action_key(action) for action in valid_actions or []}
        recent_actions = [self._grounded_action_key(action) for action in ledger.get("recent_actions", [])[-6:]]
        recent_stuck = self._grounded_recent_stuck(ledger)
        mode_priority = {
            "continue_skill": 0,
            "insert_support": 1,
            "switch_recovery": 2,
            "execute_atomic": 3,
            "fallback": 4,
        }

        def _candidate_action_type(item: Dict) -> str:
            parsed = _parse_admissible_actions([item.get("action", "")])
            return parsed[0].get("action_type", "") if parsed else ""

        def _active_graph_action_type(item: Dict) -> str:
            candidate = item.get("candidate") or {}
            instantiated = candidate.get("instantiated") or {}
            text = str(instantiated.get("text") or instantiated.get("canonical") or "")
            parsed = _parse_admissible_actions([text])
            return parsed[0].get("action_type", "") if parsed else ""

        def _state_candidate_priority(item: Dict, base_priority: int) -> int:
            action_type = item.get("state_action_type") or _candidate_action_type(item)
            graph_action_type = item.get("graph_action_type") or _active_graph_action_type(item)
            state_reason = str(item.get("decision_type", "") or "")
            holding_target = bool(ledger.get("holding_target", False))
            processed_count = int(ledger.get("processed_count", 0) or 0)
            delivered_count = int(ledger.get("delivered_count", 0) or 0)

            if state_reason in {"state_take_observed_slot", "state_go_observed_slot"}:
                return min(base_priority, 0 if graph_action_type in {"take", "go_to", "open", ""} else 2)
            if state_reason in {"state_go_observed_toggle", "state_apply_available_toggle"}:
                return min(base_priority, 0 if holding_target else 2)
            if action_type and graph_action_type and action_type == graph_action_type:
                return min(base_priority, 1)
            if state_reason in {"state_search_required_object", "state_search_required_slot"}:
                return min(base_priority, 2)
            if action_type == "take" and not holding_target:
                return min(base_priority, 2 if graph_action_type in {"take", "open", "go_to", ""} else base_priority)
            if action_type in {"heat", "cool", "clean"} and holding_target:
                return min(base_priority, 2 if graph_action_type in {action_type, "go_to", "open", ""} else base_priority)
            if action_type == "move" and holding_target:
                if processed_count > 0 or delivered_count > 0 or graph_action_type in {"move", "go_to", "open", ""}:
                    return min(base_priority, 2)
            if holding_target and state_reason in {"state_open_target_container", "state_go_target_container"}:
                return min(base_priority, 2 if graph_action_type in {"move", "go_to", "open", ""} else base_priority)
            if action_type in {"use", "examine"} and holding_target:
                return min(base_priority, 2 if graph_action_type in {action_type, "go_to", "open", "move", ""} else base_priority)
            if action_type in {"go_to", "open"} and graph_action_type in {"take", "move", "heat", "cool", "clean", "use", "examine"}:
                return min(base_priority, 3)
            return base_priority

        def _item_priority(index: int, item: Dict) -> tuple:
            mode = item.get("mode", "fallback")
            reason = str(item.get("reason", "") or "")
            priority = mode_priority.get(mode, 4)
            action_key = self._grounded_action_key(item.get("action", ""))
            if recent_stuck and mode == "switch_recovery":
                priority = -3
            if "ledger state candidate" in reason and mode != "fallback":
                priority = _state_candidate_priority(item, priority)
            if action_key and recent_actions.count(action_key) >= 2:
                priority += 3
            return (priority, index)

        ordered = sorted(
            enumerate(candidate_items),
            key=lambda item: _item_priority(item[0], item[1]),
        )
        for _, item in ordered:
            mode = item.get("mode", "fallback")
            action = item.get("action", "")
            if mode == "fallback" or not action:
                continue
            if valid_keys and self._grounded_action_key(action) not in valid_keys:
                continue
            if mode == "execute_atomic" and not (item.get("node_id") or item.get("source_skill") or item.get("edge_type")):
                continue
            decision = {
                "action": action,
                "decision_type": "grounded_graph_direct",
                "candidate": item.get("candidate"),
                "target_skill": item.get("source_skill", ""),
                "target_atomic_op": item.get("node_id", ""),
                "grounded_mode": mode,
                "grounded_reason": "Selected the highest-priority valid candidate grounded by retrieved graph/state.",
                "grounded_confidence": 1.0,
                "grounded_candidate": item,
            }
            for key in (
                "advance_to_cursor",
                "searched_source",
                "edge_type",
                "node_id",
                "source_skill",
                "target_skill",
                "target_atomic_op",
            ):
                if key in item and item.get(key) is not None:
                    decision.setdefault(key, item.get(key))
            return decision
        return None

    def _grounded_cursor_update(
        self,
        selected_item: Dict,
        execution_candidates: List[Dict],
        cursor: int,
        action: str,
    ) -> Optional[int]:
        """Update active-skill progress only for actions that actually advance it."""
        if selected_item.get("advance_to_cursor") is not None:
            return selected_item["advance_to_cursor"]
        mode = selected_item.get("mode", "")
        if mode == "continue_skill":
            return self._advance_cursor_after_action(execution_candidates, cursor, action)
        if mode in {"execute_atomic", "insert_support", "switch_recovery"}:
            parsed = _parse_admissible_actions([action])
            action_type = parsed[0].get("action_type", "") if parsed else ""
            if action_type in {"take", "move", "heat", "cool", "clean", "use", "examine"}:
                advanced = self._advance_cursor_after_action(execution_candidates, cursor, action)
                if advanced > cursor:
                    return advanced
        return None

    def _grounded_prompt(
        self,
        env_name: str,
        task_description: str,
        observation: str,
        ledger: Dict,
        candidate_items: List[Dict],
        active_skill_id: str = "",
        active_atomic_id: str = "",
        extra_context: str = "",
    ) -> str:
        node_ids = self._grounded_subgraph_node_ids(
            ledger=ledger,
            candidate_items=candidate_items,
            active_skill_id=active_skill_id,
            active_atomic_id=active_atomic_id,
            limit=16,
        )
        candidate_lines = []
        for index, item in enumerate(candidate_items[:14], start=1):
            candidate_lines.append(
                (
                    f"{index}. {item['action']} "
                    f"[mode={item.get('mode', 'fallback')}; "
                    f"node={item.get('node_id', '')}; "
                    f"skill={item.get('source_skill', '')}; "
                    f"edge={item.get('edge_type', '')}; "
                    f"reason={item.get('reason', '')}]"
                )
            )
        node_lines = [self._grounded_node_summary(node_id) for node_id in node_ids[:6]]
        edge_lines = self._grounded_ledger_edge_summaries(ledger, node_ids, limit=8)
        compact_ledger = self._grounded_compact_ledger(ledger)
        return (
            "You are the final HiSkill action grounder.\n"
            "Choose one numbered real action from the candidate list.\n"
            "Modes: continue_skill, execute_atomic, insert_support, switch_recovery, fallback.\n"
            "Prefer nodes connected by can_follow or compatible_with when selecting a new skill; execute a skill through decomposes_to AtomicOps; "
            "use insert_support only from supports edges when a precondition/state is missing; use switch_recovery only from recovers_with edges when recent actions are looping or failing; "
            "use fallback only when the retrieved subgraph cannot ground a valid action.\n"
            "Reply with only one number from the candidate list.\n"
            "Example: 1\n\n"
            f"Environment: {env_name}\n"
            f"Task:\n{task_description}\n\n"
            f"Observation:\n{observation[:1200]}\n\n"
            f"Interaction Progress Ledger:\n{json.dumps(compact_ledger, ensure_ascii=False, default=str)[:1200]}\n\n"
            f"Active skill:\n{self._grounded_node_summary(active_skill_id)}\n\n"
            f"Active atomic op:\n{self._grounded_node_summary(active_atomic_id)}\n\n"
            "Retrieved subgraph nodes:\n"
            + ("\n".join(node_lines) or "none")
            + "\n\n"
            "Relevant graph edges:\n"
            + ("\n".join(edge_lines) or "none")
            + "\n\nCandidate real actions:\n"
            + ("\n".join(candidate_lines) if candidate_lines else "none")
            + ("\n\nExtra context:\n" + extra_context[:900] if extra_context else "")
        )

    def _grounded_llm_decision(
        self,
        env_name: str,
        task_description: str,
        observation: str,
        ledger: Dict,
        candidates: List,
        active_skill_id: str = "",
        active_atomic_id: str = "",
        valid_actions: Optional[List[str]] = None,
        fallback_action: str = "",
        extra_context: str = "",
    ) -> Optional[Dict]:
        candidate_items = self._grounded_candidate_items(candidates)
        if not candidate_items and fallback_action:
            candidate_items = self._grounded_candidate_items([{"action": fallback_action, "mode": "fallback", "reason": "fallback"}])
        if not candidate_items:
            return None
        policy = self._grounded_llm_policy()
        if policy in {"auto", "direct"}:
            direct_decision = self._grounded_direct_decision(candidate_items, valid_actions=valid_actions, ledger=ledger)
            if direct_decision is not None:
                ledger["grounded_graph_direct_calls"] = int(ledger.get("grounded_graph_direct_calls", 0) or 0) + 1
                return direct_decision
            if policy == "direct":
                return None
        max_grounded_calls = int(
            getattr(self, "max_grounded_llm_calls_per_episode", self.max_llm_fallback_per_episode)
            or 0
        )
        if max_grounded_calls >= 0 and int(ledger.get("grounded_llm_calls", 0) or 0) >= max_grounded_calls:
            return None
        prompt = self._grounded_prompt(
            env_name=env_name,
            task_description=task_description,
            observation=observation,
            ledger=ledger,
            candidate_items=candidate_items,
            active_skill_id=active_skill_id,
            active_atomic_id=active_atomic_id,
            extra_context=extra_context,
        )
        response = self.llm.chat(
            [
                {"role": "system", "content": "Return only one integer. Do not return structured data or explanations."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
            max_tokens=32,
        )
        ledger["grounded_llm_calls"] = int(ledger.get("grounded_llm_calls", 0) or 0) + 1
        payload = self._grounded_json_payload(response)
        if not payload:
            payload = self._grounded_text_payload(response, candidate_items, valid_actions=valid_actions)
        mode = str(payload.get("mode", "") or "").strip()
        if mode not in self.GROUNDED_MODES:
            return None
        raw_action = str(
            payload.get("grounded_action", "")
            or payload.get("action", "")
            or payload.get("groundedAction", "")
            or ""
        ).strip()
        if not raw_action:
            try:
                candidate_index = int(payload.get("candidate_index", payload.get("candidate", 0)) or 0)
            except Exception:
                candidate_index = 0
            if 1 <= candidate_index <= len(candidate_items):
                raw_action = candidate_items[candidate_index - 1].get("action", "")
        if mode == "fallback":
            matched_action = self._grounded_match_action(raw_action, candidate_items, valid_actions=valid_actions)
            if matched_action:
                action = matched_action
            elif self._grounded_action_is_valid(raw_action, valid_actions=valid_actions):
                action = raw_action
            else:
                action = None
        else:
            action = self._grounded_match_action(raw_action, candidate_items, valid_actions=valid_actions)
        if not action:
            return None
        selected_item = next((item for item in candidate_items if self._grounded_action_key(item["action"]) == self._grounded_action_key(action)), {})
        return {
            "action": action,
            "decision_type": f"grounded_{mode}",
            "candidate": selected_item.get("candidate"),
            "target_skill": payload.get("target_skill", "") or selected_item.get("source_skill", ""),
            "target_atomic_op": payload.get("target_atomic_op", "") or selected_item.get("node_id", ""),
            "grounded_mode": mode,
            "grounded_reason": payload.get("reason", ""),
            "grounded_confidence": payload.get("confidence", 0.0),
            "grounded_llm_used": True,
            "grounded_candidate": selected_item,
        }


class SkillGraphAgent(GroundedActionMixin):
    def __init__(
        self,
        graph: nx.DiGraph,
        llm: OpenAILLM,
        top_k_skills: int = 6,
        max_llm_fallback_per_episode: int = 2,
        max_grounded_llm_calls_per_episode: int = 4,
        grounded_llm_policy: str = "llm",
        use_graph_edges: bool = True,
    ):
        self.graph = graph
        self.llm = llm
        self.top_k_skills = top_k_skills
        self.max_llm_fallback_per_episode = max_llm_fallback_per_episode
        self.max_grounded_llm_calls_per_episode = max_grounded_llm_calls_per_episode
        self.grounded_llm_policy = self._normalize_grounded_llm_policy(grounded_llm_policy)
        self.use_graph_edges = use_graph_edges

    def plan(self, task_description: str, current_observation: str = "", plan_state: Optional[Dict] = None) -> Dict:
        baseline_retrieved = retrieve_relevant_nodes(
            self.graph,
            task_description,
            current_observation=current_observation,
            top_k_skills=self.top_k_skills,
            use_graph_edges=False,
            embedding_client=self.llm,
        )
        baseline_plan = compose_plan_from_retrieval(self.graph, baseline_retrieved, use_graph_edges=False)
        retrieved = self._prepare_retrieval_for_selection(task_description, current_observation, baseline_retrieved)
        retrieved, llm_selected_skill_ids = self._llm_select_skills_for_plan(
            task_description,
            current_observation,
            retrieved,
            plan_state=plan_state,
        )
        selected_skill_ids = self._refine_selected_skills_against_baseline(
            baseline_plan["plan"],
            llm_selected_skill_ids,
            retrieved,
        )
        merged_plan = self._merge_selected_skills_into_baseline_plan(
            baseline_plan["plan"],
            selected_skill_ids,
            retrieved,
        )
        return {
            "task_type": baseline_plan["task_type"],
            "task_context": baseline_plan["task_context"],
            "plan": merged_plan,
            "selected_skill_ids": selected_skill_ids,
            "retrieved_skills": [skill.get("node_id") for skill in retrieved.get("skills", [])],
            "retrieved_atomic_ops": [atomic.get("node_id") for atomic in retrieved.get("atomic_ops", [])],
            "subgraph_node_ids": retrieved.get("subgraph_node_ids", []),
            "subgraph_edges": retrieved.get("subgraph_edges", []),
            "subgraph_stats": retrieved.get("subgraph_stats", {}),
        }

    def flush_cache(self):
        if hasattr(self.llm, "flush_cache"):
            self.llm.flush_cache()

    def _clone_retrieved(self, retrieved: Dict) -> Dict:
        return {
            "task_type": retrieved.get("task_type", ""),
            "task_context": dict(retrieved.get("task_context", {})),
            "skills": [dict(skill) for skill in retrieved.get("skills", [])],
            "atomic_ops": [dict(atomic) for atomic in retrieved.get("atomic_ops", [])],
            "subgraph_node_ids": list(retrieved.get("subgraph_node_ids", []) or []),
            "subgraph_edges": [dict(edge) for edge in retrieved.get("subgraph_edges", []) or []],
            "subgraph_stats": dict(retrieved.get("subgraph_stats", {}) or {}),
        }

    def _skill_quality_signature(self, skill_node: Dict, task_context: Dict[str, str]) -> Tuple[float, List[str]]:
        action_types = []
        for op_id in skill_node.get("core_ops", []):
            if op_id in self.graph.nodes:
                action_types.append(self.graph.nodes[op_id].get("action_type", "unknown"))
        pattern_hits = 0.1 * len(set(action_types))
        arg_candidates = skill_node.get("arg_candidates", {}) or {}
        source_by_object = arg_candidates.get("source_by_object", {})
        specificity = 0.0
        target_object = task_context.get("target_object", "")
        target_receptacle = task_context.get("target_receptacle", "")
        toggle_object = task_context.get("toggle_object", "")
        if target_object and target_object in source_by_object:
            specificity += 2.0
        examples_text = " ".join(skill_node.get("examples", [])[:3]).lower()
        if target_receptacle and target_receptacle in examples_text:
            specificity += 1.0
        if toggle_object and toggle_object in examples_text:
            specificity += 0.8
        specificity += 0.2 * len(set(action_types))
        return specificity + pattern_hits, action_types

    def _skill_action_types_by_id(self, skill_id: str) -> List[str]:
        if skill_id not in self.graph.nodes:
            return []
        skill_node = self.graph.nodes[skill_id]
        action_types = []
        for op_id in skill_node.get("core_ops", []):
            if op_id in self.graph.nodes:
                action_types.append(self.graph.nodes[op_id].get("action_type", "unknown"))
        return action_types

    def _skill_metadata_map(self, retrieved: Dict) -> Dict[str, Dict]:
        return {
            skill["node_id"]: skill
            for skill in retrieved.get("skills", [])
            if skill.get("node_id") in self.graph.nodes
        }

    def _edge_relation_types(self, source_skill_id: str, candidate_skill_id: str) -> List[str]:
        if not self.use_graph_edges or source_skill_id not in self.graph or candidate_skill_id not in self.graph:
            return []
        relation_types = []
        for _, dst, edge_data in self.graph.out_edges(source_skill_id, data=True):
            if dst != candidate_skill_id:
                continue
            for edge_type in ["can_follow", "compatible_with", "supports", "recovers_with"]:
                if edge_has_type(edge_data, edge_type) and edge_type not in relation_types:
                    relation_types.append(edge_type)
        return relation_types

    def _edge_relation_bonus(self, source_skill_id: str, candidate_skill_id: str) -> Tuple[float, List[str]]:
        relation_types = self._edge_relation_types(source_skill_id, candidate_skill_id)
        relation_bonus = 0.0
        if "can_follow" in relation_types:
            relation_bonus += 0.30
        if "compatible_with" in relation_types:
            relation_bonus += 0.12
        if "supports" in relation_types:
            relation_bonus += 0.08
        if "recovers_with" in relation_types:
            relation_bonus += 0.05
        return relation_bonus, relation_types

    def _prepare_retrieval_for_selection(self, task_description: str, current_observation: str, baseline_retrieved: Dict) -> Dict:
        prepared = self._clone_retrieved(baseline_retrieved)
        if not self.use_graph_edges:
            for rank, skill in enumerate(prepared.get("skills", [])):
                skill["retrieval_rank"] = rank
            return prepared

        edge_retrieved = retrieve_relevant_nodes(
            self.graph,
            task_description,
            current_observation=current_observation,
            top_k_skills=self.top_k_skills,
            use_graph_edges=True,
            embedding_client=self.llm,
        )
        prepared["subgraph_node_ids"] = list(edge_retrieved.get("subgraph_node_ids", []) or [])
        prepared["subgraph_edges"] = [dict(edge) for edge in edge_retrieved.get("subgraph_edges", []) or []]
        prepared["subgraph_stats"] = dict(edge_retrieved.get("subgraph_stats", {}) or {})
        baseline_skills = [dict(skill) for skill in prepared.get("skills", [])]
        combined_skills = []
        seen = set()

        def add_skill(skill: Dict, candidate_source: str) -> None:
            node_id = skill.get("node_id")
            if node_id in seen or node_id not in self.graph.nodes:
                return
            item = dict(skill)
            item.setdefault("candidate_source", candidate_source)
            item.setdefault("edge_relation_types", [])
            item.setdefault("edge_relation_bonus", 0.0)
            combined_skills.append(item)
            seen.add(node_id)

        primary_skill_id = baseline_skills[0]["node_id"] if baseline_skills else ""
        primary_actions = set(self._skill_action_types_by_id(primary_skill_id))
        primary_skill = []
        if baseline_skills:
            primary_item = dict(baseline_skills[0])
            primary_item.setdefault("candidate_source", "node_baseline")
            primary_item.setdefault("edge_relation_types", [])
            primary_item.setdefault("edge_relation_bonus", 0.0)
            primary_skill = [primary_item]
            seen.add(primary_skill_id)

        baseline_secondary = []
        for skill in baseline_skills[1:]:
            item = dict(skill)
            item.setdefault("candidate_source", "node_baseline")
            item.setdefault("edge_relation_types", [])
            item.setdefault("edge_relation_bonus", 0.0)
            baseline_secondary.append(item)
            seen.add(item.get("node_id"))

        edge_augmented = []
        for skill in edge_retrieved.get("skills", []):
            skill_id = skill.get("node_id")
            if skill_id in seen or skill_id not in self.graph.nodes:
                continue
            relation_bonus, relation_types = self._edge_relation_bonus(primary_skill_id, skill_id)
            action_gain = len(set(self._skill_action_types_by_id(skill_id)) - primary_actions)
            if not relation_types and action_gain <= 0:
                continue
            item = dict(skill)
            item["candidate_source"] = "edge_guided"
            item["edge_relation_types"] = relation_types
            item["edge_relation_bonus"] = relation_bonus + 0.10 * action_gain
            item["retrieval_score"] = float(item.get("retrieval_score", 0.0)) + item["edge_relation_bonus"]
            edge_augmented.append(item)

        edge_augmented.sort(
            key=lambda skill: (
                0 if "can_follow" in skill.get("edge_relation_types", []) else 1,
                -float(skill.get("retrieval_score", 0.0)),
                -float(skill.get("edge_relation_bonus", 0.0)),
                int(skill.get("retrieval_rank", 10**6)),
            ),
        )
        for skill in edge_augmented[:2]:
            add_skill(skill, "edge_guided")

        secondary_skills = baseline_secondary + combined_skills
        secondary_skills.sort(
            key=lambda skill: (
                0 if "can_follow" in skill.get("edge_relation_types", []) else 1,
                -(float(skill.get("retrieval_score", 0.0)) + (0.05 if skill.get("candidate_source") == "node_baseline" else 0.0)),
                0 if skill.get("candidate_source") == "node_baseline" else 1,
                -float(skill.get("edge_relation_bonus", 0.0)),
                int(skill.get("retrieval_rank", 10**6)),
            ),
        )
        prepared["skills"] = (primary_skill + secondary_skills)[: self.top_k_skills]
        for rank, skill in enumerate(prepared["skills"]):
            skill["retrieval_rank"] = rank
        return prepared

    def _should_replace_primary_skill(
        self,
        baseline_primary_id: str,
        candidate_skill_id: str,
        retrieved: Dict,
    ) -> bool:
        if not baseline_primary_id or baseline_primary_id == candidate_skill_id:
            return False
        if baseline_primary_id not in self.graph.nodes or candidate_skill_id not in self.graph.nodes:
            return False
        task_context = retrieved.get("task_context", {})
        baseline_quality, baseline_actions = self._skill_quality_signature(self.graph.nodes[baseline_primary_id], task_context)
        candidate_quality, candidate_actions = self._skill_quality_signature(self.graph.nodes[candidate_skill_id], task_context)
        action_gain = len(set(candidate_actions) - set(baseline_actions))
        metadata = self._skill_metadata_map(retrieved)
        retrieval_delta = float(metadata.get(candidate_skill_id, {}).get("retrieval_score", 0.0)) - float(
            metadata.get(baseline_primary_id, {}).get("retrieval_score", 0.0)
        )
        if candidate_quality >= baseline_quality + 1.0:
            return True
        if candidate_quality >= baseline_quality + 0.6 and action_gain >= 1 and retrieval_delta >= -0.25:
            return True
        return False

    def _score_followup_skill(
        self,
        primary_skill_id: str,
        candidate_skill_id: str,
        covered_actions: List[str],
        baseline_second_id: str,
        retrieved: Dict,
    ) -> float:
        if candidate_skill_id == primary_skill_id or candidate_skill_id not in self.graph.nodes:
            return -10**6
        candidate_actions = self._skill_action_types_by_id(candidate_skill_id)
        action_gain = len(set(candidate_actions) - set(covered_actions))
        relation_bonus, relation_types = self._edge_relation_bonus(primary_skill_id, candidate_skill_id)
        metadata = self._skill_metadata_map(retrieved)
        retrieval_score = float(metadata.get(candidate_skill_id, {}).get("retrieval_score", 0.0))
        task_context = retrieved.get("task_context", {})
        quality, _ = self._skill_quality_signature(self.graph.nodes[candidate_skill_id], task_context)
        score = 0.45 * action_gain + relation_bonus + 0.02 * retrieval_score + 0.03 * quality
        if "can_follow" in relation_types:
            score += 0.25
        elif "compatible_with" in relation_types:
            score += 0.08
        if candidate_skill_id == baseline_second_id:
            score += 0.10
        if not relation_types and action_gain <= 0:
            score -= 0.75
        return score

    def _refine_selected_skills_against_baseline(
        self,
        baseline_plan: List[Dict],
        selected_skill_ids: List[str],
        retrieved: Dict,
    ) -> List[str]:
        baseline_skill_ids = [item["id"] for item in baseline_plan if item.get("type") == "skill" and item.get("id") in self.graph.nodes]
        valid_selected = []
        seen = set()
        valid_retrieved = {skill.get("node_id") for skill in retrieved.get("skills", [])}
        for skill_id in selected_skill_ids[:2]:
            if skill_id in seen or skill_id not in valid_retrieved or skill_id not in self.graph.nodes:
                continue
            valid_selected.append(skill_id)
            seen.add(skill_id)
        if not valid_selected:
            return []

        baseline_primary_id = baseline_skill_ids[0] if baseline_skill_ids else ""
        baseline_second_id = baseline_skill_ids[1] if len(baseline_skill_ids) > 1 else ""
        primary_skill_id = baseline_primary_id
        refined = []
        changed = False

        if not primary_skill_id:
            primary_skill_id = valid_selected[0]
            refined.append(primary_skill_id)
            changed = True
        elif valid_selected[0] != baseline_primary_id and self._should_replace_primary_skill(
            baseline_primary_id,
            valid_selected[0],
            retrieved,
        ):
            primary_skill_id = valid_selected[0]
            refined.append(primary_skill_id)
            changed = True

        if primary_skill_id:
            followup_candidates = []
            followup_seen = set()
            for skill_id in valid_selected:
                if skill_id == primary_skill_id or skill_id in followup_seen:
                    continue
                followup_candidates.append(skill_id)
                followup_seen.add(skill_id)
            if baseline_second_id and baseline_second_id != primary_skill_id and baseline_second_id not in followup_seen:
                followup_candidates.append(baseline_second_id)
            covered_actions = self._skill_action_types_by_id(primary_skill_id)
            best_second_id = ""
            best_second_score = -10**6
            for skill_id in followup_candidates:
                score = self._score_followup_skill(
                    primary_skill_id,
                    skill_id,
                    covered_actions,
                    baseline_second_id,
                    retrieved,
                )
                if score > best_second_score:
                    best_second_score = score
                    best_second_id = skill_id
            if best_second_id and best_second_id != baseline_second_id and best_second_score >= 0.55:
                if not refined and baseline_primary_id:
                    refined.append(baseline_primary_id)
                if best_second_id not in refined:
                    refined.append(best_second_id)
                changed = True

        if not changed:
            return []
        return refined

    def _merge_selected_skills_into_baseline_plan(
        self,
        baseline_plan: List[Dict],
        selected_skill_ids: List[str],
        retrieved: Dict,
    ) -> List[Dict]:
        if not selected_skill_ids:
            return deepcopy(baseline_plan)

        plan_by_skill = {
            item["id"]: dict(item)
            for item in baseline_plan
            if item.get("type") == "skill"
        }
        baseline_skill_ids = [item["id"] for item in baseline_plan if item.get("type") == "skill"]
        replaced_skill_ids = set()
        if baseline_skill_ids and selected_skill_ids:
            if selected_skill_ids[0] != baseline_skill_ids[0]:
                replaced_skill_ids.add(baseline_skill_ids[0])
            if len(selected_skill_ids) >= 2 and len(baseline_skill_ids) >= 2:
                if selected_skill_ids[1] != baseline_skill_ids[1]:
                    replaced_skill_ids.add(baseline_skill_ids[1])
            elif len(selected_skill_ids) >= 2 and len(baseline_skill_ids) == 1:
                replaced_skill_ids.add(baseline_skill_ids[0])
        retrieved_skill_ids = {skill["node_id"] for skill in retrieved.get("skills", [])}

        merged = []
        seen = set()
        for skill_id in selected_skill_ids:
            if skill_id in seen or skill_id not in retrieved_skill_ids:
                continue
            item = dict(plan_by_skill.get(skill_id, {"type": "skill", "id": skill_id, "reason": "llm_selected"}))
            item["reason"] = "llm_selected"
            merged.append(item)
            seen.add(skill_id)

        for item in baseline_plan:
            key = (item.get("type"), item.get("id"))
            if item.get("type") == "skill":
                if item["id"] in seen:
                    continue
                if item["id"] in replaced_skill_ids:
                    continue
                seen.add(item["id"])
            else:
                if key in seen:
                    continue
                seen.add(key)
            merged.append(dict(item))
        return merged

    def _build_alfworld_state_summary(self, task_description: str, current_observation: str, plan_state: Optional[Dict]) -> str:
        task_context = parse_alfworld_goal(task_description)
        lines = [
            f"task_type={task_context.get('task_type', '')}",
            f"target_object={task_context.get('target_object', '')}",
            f"target_receptacle={task_context.get('target_receptacle', '')}",
            f"toggle_object={task_context.get('toggle_object', '')}",
            f"current_observation={current_observation[:600]}",
        ]
        if plan_state:
            lines.extend(
                [
                    f"current_location={plan_state.get('current_location_raw', '')}",
                    f"holding_target={plan_state.get('holding_target', False)}",
                    f"processed_count={plan_state.get('processed_count', 0)}",
                    f"delivered_count={plan_state.get('delivered_count', 0)}",
                    f"used_toggle={plan_state.get('used_toggle', False)}",
                    f"toggle_effective_for_target={self._toggle_effective_for_target(plan_state)}",
                    f"visible_slot_locations={plan_state.get('visible_slot_locations', {})}",
                    f"visited_sources={plan_state.get('visited_sources', [])[:6]}",
                    f"visited_locations={plan_state.get('visited_locations_raw', [])[:6]}",
                    f"recent_actions={plan_state.get('recent_actions', [])[-6:]}",
                    f"recent_decisions={plan_state.get('recent_decisions', [])[-6:]}",
                ]
            )
        return "\n".join(lines)

    def _llm_select_skills_for_plan(
        self,
        task_description: str,
        current_observation: str,
        retrieved: Dict,
        plan_state: Optional[Dict] = None,
    ) -> tuple[Dict, List[str]]:
        skills = retrieved.get("skills", [])
        if len(skills) <= 1:
            for idx, skill in enumerate(skills):
                skill["selection_priority"] = idx
            return retrieved, []

        top_score = float(skills[0].get("retrieval_score", 0.0))
        ambiguous_candidates = [
            skill for skill in skills
            if top_score - float(skill.get("retrieval_score", top_score)) <= 1.0
        ][:4]
        if len(ambiguous_candidates) <= 1:
            for idx, skill in enumerate(skills):
                skill["selection_priority"] = idx
            return retrieved, []

        state_summary = self._build_alfworld_state_summary(task_description, current_observation, plan_state)
        candidate_lines = []
        default_primary_id = ambiguous_candidates[0]["node_id"] if ambiguous_candidates else ""
        for skill in ambiguous_candidates:
            relation_types = self._edge_relation_types(default_primary_id, skill["node_id"]) if default_primary_id else []
            candidate_lines.append(
                "\n".join(
                    [
                        f"- skill_id: {skill['node_id']}",
                        f"  retrieval_rank: {skill.get('retrieval_rank', -1)}",
                        f"  retrieval_score: {skill.get('retrieval_score', 0.0):.2f}",
                        f"  relation_to_default: {', '.join(relation_types) if relation_types else 'none'}",
                        f"  name: {skill.get('name', skill['node_id'])}",
                        f"  description: {skill.get('description', '')}",
                        f"  examples: {' | '.join(skill.get('examples', [])[:2])}",
                        f"  failure_modes: {' | '.join(skill.get('failure_modes', [])[:2])}",
                    ]
                )
            )
        prompt = _build_alfworld_rerank_prompt(
            task_description=task_description,
            state_summary=state_summary,
            default_primary_id=default_primary_id,
            candidate_lines=candidate_lines,
        )
        try:
            response = self.llm.chat([{"role": "user", "content": prompt}], temperature=0.0, max_tokens=120).strip()
        except Exception:
            response = ""

        selected_skill_ids = _extract_selected_skill_ids_from_response(
            response=response,
            ambiguous_candidates=ambiguous_candidates,
            max_ids=2,
        )

        if not selected_skill_ids:
            for idx, skill in enumerate(skills):
                skill["selection_priority"] = idx
            return retrieved, []

        selected_set = set(selected_skill_ids)
        reordered = [skill for skill in skills if skill["node_id"] in selected_set]
        reordered.sort(key=lambda skill: selected_skill_ids.index(skill["node_id"]))
        reordered.extend([skill for skill in skills if skill["node_id"] not in selected_set])
        for idx, skill in enumerate(reordered):
            skill["selection_priority"] = idx
        retrieved["skills"] = reordered
        return retrieved, selected_skill_ids

    def _has_alfworld_progress(self, plan_state: Dict) -> bool:
        return any(
            [
                plan_state.get("holding_target", False),
                int(plan_state.get("processed_count", 0)) > 0,
                int(plan_state.get("delivered_count", 0)) > 0,
                plan_state.get("used_toggle", False),
            ]
        )

    def _maybe_refresh_skill_selection(self, task_description: str, observation: str, plan_state: Dict) -> None:
        if plan_state.get("skill_reselection_count", 0) >= 1:
            return
        if plan_state.get("step_count", 0) < 4:
            return
        if self._has_alfworld_progress(plan_state):
            return
        if not self._grounded_recent_stuck(plan_state):
            return
        plan = self.plan(task_description, observation, plan_state=plan_state)
        if not plan.get("selected_skill_ids"):
            return
        plan_state["plan"] = plan["plan"]
        plan_state["selected_skill_ids"] = plan.get("selected_skill_ids", [])
        plan_state["retrieved_skill_ids"] = plan.get("retrieved_skills", [])
        plan_state["retrieved_atomic_ops"] = plan.get("retrieved_atomic_ops", [])
        plan_state["subgraph_node_ids"] = plan.get("subgraph_node_ids", [])
        plan_state["subgraph_edges"] = plan.get("subgraph_edges", [])
        plan_state["subgraph_stats"] = plan.get("subgraph_stats", {})
        plan_state["cursor"] = 0
        plan_state["skill_reselection_count"] = plan_state.get("skill_reselection_count", 0) + 1

    def _flatten_execution_candidates(self, task_context: Dict[str, str], plan_state: Dict) -> List[Dict]:
        execution_candidates = []
        current_states = self._alfworld_state_features(task_context, plan_state)
        for plan_item in plan_state["plan"]:
            if plan_item["type"] == "skill":
                skill_node = self.graph.nodes[plan_item["id"]]
                queued_ops = []
                if self._state_match_ratio(skill_node.get("prestates", []), current_states) < 0.5:
                    queued_ops.extend(self._non_core_support_ops(skill_node))
                queued_ops.extend(skill_node.get("core_ops", []))
                support_ops = set(self._non_core_support_ops(skill_node))
                seen_ops = set()
                for op_id in queued_ops:
                    if op_id in seen_ops or op_id not in self.graph.nodes:
                        continue
                    seen_ops.add(op_id)
                    atomic_node = self.graph.nodes[op_id]
                    execution_candidates.append(
                        {
                            "type": "atomic",
                            "source_skill": plan_item["id"],
                            "source_skill_node": skill_node,
                            "node_id": op_id,
                            "atomic_node": atomic_node,
                            "candidate_role": "support" if op_id in support_ops else "core",
                            "instantiated": self._instantiate_atomic_op(atomic_node, task_context, skill_node=skill_node),
                        }
                    )
            else:
                atomic_node = self.graph.nodes[plan_item["id"]]
                execution_candidates.append(
                    {
                        "type": "atomic",
                        "source_skill": None,
                        "source_skill_node": None,
                        "node_id": plan_item["id"],
                        "atomic_node": atomic_node,
                        "candidate_role": "core",
                        "instantiated": self._instantiate_atomic_op(atomic_node, task_context),
                    }
                )
        return execution_candidates

    @staticmethod
    def _state_match_ratio(required_states: List[str], current_states: set[str]) -> float:
        required = [state for state in required_states if state]
        if not required:
            return 1.0
        return len(set(required) & current_states) / max(1, len(set(required)))

    def _alfworld_state_features(self, task_context: Dict[str, str], plan_state: Dict) -> set[str]:
        features = set()
        current_location = canonicalize_action_string(plan_state.get("current_location_raw", ""))
        if current_location:
            features.add("location_progress")
        target_receptacle = canonicalize_action_string(task_context.get("target_receptacle", ""))
        holding_target = bool(plan_state.get("holding_target", False))
        if not holding_target or (target_receptacle and not _alfworld_slot_matches(target_receptacle, current_location)):
            features.add("navigation_needed")
        if holding_target:
            features.add("holding_target")
        known_target_sources = {
            canonicalize_action_string(source)
            for source, remaining in (plan_state.get("known_target_sources", {}) or {}).items()
            if int(remaining) > 0
        }
        visible_target_locations = {
            canonicalize_action_string(source)
            for source, remaining in ((plan_state.get("visible_slot_locations", {}) or {}).get("target_object", {}) or {}).items()
            if int(remaining) > 0
        }
        known_target_sources |= visible_target_locations
        if known_target_sources or canonicalize_action_string(task_context.get("source_receptacle", "")):
            features.add("target_located")
        if self._toggle_effective_for_target(plan_state):
            features.add("target_visible")
        process_action = self._planned_process_action(plan_state)
        if process_action and holding_target:
            features.add("tool_ready")
        if int(plan_state.get("processed_count", 0)) > 0:
            features.add("process_progress")
        if int(plan_state.get("delivered_count", 0)) > 0:
            features.add("target_placed")
        return features

    @staticmethod
    def _toggle_effective_for_target(plan_state: Dict) -> bool:
        if not plan_state.get("used_toggle", False):
            return False
        toggle_step = int(plan_state.get("toggle_step", -1) or -1)
        target_acquired_step = int(plan_state.get("target_acquired_step", -1) or -1)
        if target_acquired_step < 0:
            return True
        return toggle_step >= target_acquired_step

    @staticmethod
    def _visible_slot_location_candidates(plan_state: Dict, slot_key: str) -> List[str]:
        location_counts = ((plan_state.get("visible_slot_locations", {}) or {}).get(slot_key, {}) or {})
        ordered = sorted(
            (
                (str(raw_location).lower().strip(), int(count))
                for raw_location, count in location_counts.items()
                if str(raw_location).strip() and int(count) > 0
            ),
            key=lambda item: (-item[1], item[0]),
        )
        return [raw_location for raw_location, _ in ordered]

    def _edge_neighbor_action(
        self,
        neighbor_node: Dict,
        task_context: Dict[str, str],
        admissible_actions: List[str],
        plan_state: Dict,
        candidate: Optional[Dict],
        decision_type: str,
    ) -> Optional[Dict]:
        recent_actions = set(plan_state.get("recent_actions", [])[-4:])
        recent_window = [action.lower() for action in plan_state.get("recent_actions", [])[-10:]]
        visited_locations_raw = set(plan_state.get("visited_locations_raw", []))
        holding_target = bool(plan_state.get("holding_target", False))
        target_receptacle = canonicalize_action_string(task_context.get("target_receptacle", ""))
        process_tool = canonicalize_action_string(
            task_context.get("heat_tool", "") or task_context.get("cool_tool", "") or task_context.get("clean_tool", "")
        )

        def _try_atomic(atomic_node: Dict, skill_node: Optional[Dict] = None) -> Optional[Dict]:
            desired_atomic = self._instantiate_atomic_op(atomic_node, task_context, skill_node=skill_node)
            matched = self._find_best_action_match(desired_atomic, admissible_actions)
            if not matched:
                return None
            lowered = matched.lower()
            parsed = _parse_admissible_actions([matched])[0]
            if lowered in recent_actions or recent_window.count(lowered) >= 2:
                return None
            if atomic_node.get("action_type") == "go_to":
                raw_location = lowered[len("go to "):].strip()
                if raw_location in visited_locations_raw:
                    return None
            if atomic_node.get("action_type") in {"go_to", "open"}:
                target_location = parsed.get("location", "")
                if target_receptacle and _alfworld_slot_matches(target_receptacle, target_location) and not holding_target:
                    return None
                if process_tool and _alfworld_slot_matches(process_tool, target_location) and not holding_target:
                    return None
            return {
                "action": matched,
                "decision_type": decision_type,
                "candidate": candidate,
            }

        if neighbor_node.get("node_type") == "atomic":
            return _try_atomic(neighbor_node)
        if neighbor_node.get("node_type") == "skill":
            skill_node = self.graph.nodes.get(neighbor_node["node_id"], {})
            for op_id in self._non_core_support_ops(skill_node) + list(skill_node.get("core_ops", [])):
                if op_id not in self.graph.nodes:
                    continue
                action = _try_atomic(self.graph.nodes[op_id] | {"node_id": op_id}, skill_node=skill_node)
                if action:
                    return action
        return None

    def _action_matches_candidate(self, raw_action: str, candidate: Dict) -> bool:
        parsed = _parse_admissible_actions([raw_action])[0]
        desired = candidate["instantiated"]
        desired_text = desired["text"].lower()
        desired_parts = _parse_admissible_actions([desired_text])[0]
        if desired["canonical"] == canonicalize_action_string(raw_action):
            return True
        if parsed["action_type"] != desired_parts["action_type"]:
            return False
        if (
            parsed["action_type"] == "take"
            and desired_parts.get("object")
            and _alfworld_slot_matches(desired_parts["object"], parsed.get("object", ""))
        ):
            return True
        for key in ("object", "location", "source", "destination", "tool"):
            desired_value = desired_parts.get(key, "")
            if desired_value and not _alfworld_slot_matches(desired_value, parsed.get(key, "")):
                return False
        return True

    def _advance_cursor_after_action(self, execution_candidates: List[Dict], cursor: int, raw_action: str) -> int:
        if not execution_candidates:
            return 0
        start = max(0, cursor)
        if start < len(execution_candidates) and self._action_matches_candidate(raw_action, execution_candidates[start]):
            return start + 1
        start_skill = execution_candidates[start].get("source_skill") if start < len(execution_candidates) else None
        for index in range(start, len(execution_candidates)):
            if start_skill and execution_candidates[index].get("source_skill") != start_skill:
                break
            if self._action_matches_candidate(raw_action, execution_candidates[index]):
                return index + 1
        return cursor

    @staticmethod
    def _is_satisfied_alfworld_virtual_atomic(candidate: Optional[Dict]) -> bool:
        if not candidate:
            return False
        atomic = candidate.get("source_skill_node", {})
        node_id = candidate.get("node_id", "")
        if node_id:
            atomic = candidate.get("atomic_node") or atomic
        action_type = ""
        if node_id:
            action_type = str((candidate.get("atomic_node") or {}).get("action_type", "")).lower()
        if not action_type:
            instantiated = candidate.get("instantiated", {}) or {}
            action_type = str(instantiated.get("canonical") or instantiated.get("text") or "").lower().strip()
        return action_type in {"observe", "start", "observe_room", "start_episode"}

    def _skip_satisfied_alfworld_virtual_cursor(self, execution_candidates: List[Dict], cursor: int) -> int:
        cursor = max(0, cursor)
        while cursor < len(execution_candidates) - 1:
            candidate = execution_candidates[cursor]
            node_id = candidate.get("node_id")
            if node_id in self.graph.nodes:
                candidate = candidate | {"atomic_node": self.graph.nodes[node_id]}
            if not self._is_satisfied_alfworld_virtual_atomic(candidate):
                break
            cursor += 1
        return cursor

    def _plan_source_candidates(self, task_context: Dict[str, str], skill_node: Dict, plan_state: Optional[Dict] = None) -> List[str]:
        target_object = task_context.get("target_object", "")
        target_receptacle = task_context.get("target_receptacle", "")
        object_count = int(task_context.get("object_count", "1") or "1")
        arg_candidates = skill_node.get("arg_candidates", {}) if skill_node else {}
        source_by_object = arg_candidates.get("source_by_object", {})
        ordered = []

        def add_source(source: str) -> None:
            source = canonicalize_action_string(source)
            if not source:
                return
            if object_count > 1 and _alfworld_slot_matches(target_receptacle, source):
                return
            if source not in ordered:
                ordered.append(source)

        if task_context.get("source_receptacle"):
            add_source(task_context["source_receptacle"])
        for source in source_by_object.get(target_object, []):
            add_source(source)
        for source in arg_candidates.get("source", []):
            add_source(source)
        if task_context.get("work_receptacle"):
            add_source(task_context["work_receptacle"])
        for key, value in task_context.items():
            if key.endswith("_tool"):
                add_source(value)
        return ordered

    def _plan_location_candidates(
        self,
        task_context: Dict[str, str],
        plan_state: Dict,
        candidate: Optional[Dict] = None,
        slot_key: str = "",
    ) -> List[str]:
        ordered: List[str] = []

        def add_location(location: str) -> None:
            normalized = canonicalize_action_string(location)
            if normalized and normalized not in ordered:
                ordered.append(normalized)

        slot_key = slot_key or ""
        slot_value = canonicalize_action_string(task_context.get(slot_key, "")) if slot_key else ""
        for raw_location in self._visible_slot_location_candidates(plan_state, slot_key):
            add_location(raw_location)
        if slot_key in {"", "target_object"}:
            if task_context.get("source_receptacle"):
                add_location(task_context["source_receptacle"])
            if task_context.get("work_receptacle"):
                add_location(task_context["work_receptacle"])
        if slot_key in {"", "toggle_object"}:
            for key, value in task_context.items():
                if key.endswith("_tool"):
                    add_location(value)
        skill_nodes = []
        if candidate and candidate.get("source_skill_node"):
            skill_nodes.append(candidate["source_skill_node"])
        for item in plan_state.get("plan", []) or []:
            if item.get("type") == "skill" and item.get("id") in self.graph.nodes:
                skill_nodes.append(self.graph.nodes[item["id"]])
        for skill_node in skill_nodes:
            arg_candidates = skill_node.get("arg_candidates", {}) or {}
            source_by_object = arg_candidates.get("source_by_object", {}) or {}
            if slot_key == "target_object" and slot_value:
                for value in source_by_object.get(slot_value, []) or []:
                    add_location(str(value))
            for key in ("source", "location", "destination", "tool"):
                values = arg_candidates.get(key, []) or []
                if isinstance(values, list):
                    for value in values:
                        add_location(str(value))
            if slot_key in {"", "target_object"}:
                source_values = source_by_object.values()
            else:
                source_values = []
            for values in source_values:
                if isinstance(values, list):
                    for value in values:
                        add_location(str(value))
            for op_id in list(skill_node.get("core_ops", []) or []) + list(skill_node.get("support_ops", []) or []):
                if op_id not in self.graph.nodes:
                    continue
                atomic_node = self.graph.nodes[op_id]
                args = atomic_node.get("args", {}) or {}
                action_type = str(atomic_node.get("action_type", "") or "")
                if slot_key == "toggle_object" and action_type == "use":
                    inferred = _infer_graph_slot_from_atomic(atomic_node, slot_key, "location")
                    add_location(inferred)
                for key in ("source", "location", "destination", "tool"):
                    value = args.get(key, "")
                    if isinstance(value, str) and value and not value.startswith("{"):
                        add_location(value)
        return ordered

    def _next_source_navigation(
        self,
        parsed_admissible: List[Dict],
        source_candidates: List[str],
        visited_sources: set,
        visited_locations_raw: set,
        recent_locations_raw: Optional[set] = None,
    ) -> Optional[Tuple[str, str]]:
        recent_locations_raw = recent_locations_raw or set()
        visited_family_counts = Counter(
            _strip_instance_suffix(location)
            for location in (set(visited_sources) | set(visited_locations_raw))
            if _strip_instance_suffix(location)
        )
        for source in source_candidates:
            source_key = canonicalize_action_string(source)
            source_family = _strip_instance_suffix(source_key)
            if source_family and not _has_instance_suffix(source_key) and visited_family_counts[source_family] >= 4:
                continue
            for item in parsed_admissible:
                if item["action_type"] != "go_to":
                    continue
                raw_location = _raw_location_name(item)
                canonical_location = item["location"]
                if not raw_location:
                    continue
                if source_key not in {raw_location, canonical_location}:
                    continue
                if raw_location in visited_sources or raw_location in visited_locations_raw or raw_location in recent_locations_raw:
                    continue
                return item["raw"], raw_location
        return None

    def _target_search_action(
        self,
        parsed_admissible: List[Dict],
        task_context: Dict[str, str],
        plan_state: Dict,
        preferred_locations: Optional[List[str]] = None,
    ) -> Optional[Tuple[str, str]]:
        """Find the next evidence-gathering action for an unfound target object."""
        current_location_raw = str(plan_state.get("current_location_raw", "") or "").lower().strip()
        opened_receptacles_raw = set(plan_state.get("opened_receptacles_raw", []))
        visited_locations_raw = set(plan_state.get("visited_locations_raw", []))
        recent_actions = {canonicalize_action_string(action) for action in plan_state.get("recent_actions", [])[-4:]}
        recent_locations_raw = {
            canonicalize_action_string(action[len("go to "):])
            for action in plan_state.get("recent_actions", [])[-4:]
            if action.startswith("go to ")
        }

        if current_location_raw and current_location_raw not in opened_receptacles_raw:
            open_current = self._open_action_exact(parsed_admissible, current_location_raw)
            if open_current and canonicalize_action_string(open_current) not in recent_actions:
                return open_current, current_location_raw

        blocked_locations = set()
        target_receptacle = canonicalize_action_string(task_context.get("target_receptacle", ""))
        if target_receptacle and not plan_state.get("holding_target", False):
            blocked_locations.add(target_receptacle)
        next_location = self._pick_next_unvisited_location(
            parsed_admissible,
            visited_locations_raw=visited_locations_raw,
            opened_receptacles_raw=opened_receptacles_raw,
            blocked_locations=blocked_locations | recent_locations_raw,
            preferred_locations=preferred_locations or [],
        )
        if next_location:
            nav = self._navigation_action_exact(parsed_admissible, next_location)
            if nav:
                return nav, next_location
        return None

    def _navigation_action(self, parsed_admissible: List[Dict], location: str) -> Optional[str]:
        for item in parsed_admissible:
            if item["action_type"] == "go_to" and location and location in item["location"]:
                return item["raw"]
        return None

    def _navigation_action_exact(self, parsed_admissible: List[Dict], raw_location: str) -> Optional[str]:
        target = raw_location.lower().strip()
        for item in parsed_admissible:
            if item["action_type"] == "go_to" and _raw_location_name(item) == target:
                return item["raw"]
        return None

    def _open_action(self, parsed_admissible: List[Dict], location: str) -> Optional[str]:
        for item in parsed_admissible:
            if item["action_type"] == "open" and location and location in item["location"]:
                return item["raw"]
        return None

    def _open_action_exact(self, parsed_admissible: List[Dict], raw_location: str) -> Optional[str]:
        target = raw_location.lower().strip()
        for item in parsed_admissible:
            if item["action_type"] == "open" and _raw_location_name(item) == target:
                return item["raw"]
        return None

    def _pick_next_unvisited_location(
        self,
        parsed_admissible: List[Dict],
        visited_locations_raw: set,
        opened_receptacles_raw: set,
        blocked_locations: set,
        preferred_locations: Optional[List[str]] = None,
    ) -> Optional[str]:
        preferred_rank = {}
        for index, source in enumerate(preferred_locations or []):
            key = canonicalize_action_string(source)
            if key and key not in preferred_rank:
                preferred_rank[key] = index
        visited_family_counts = Counter(
            _strip_instance_suffix(location)
            for location in (set(visited_locations_raw) | set(opened_receptacles_raw))
            if _strip_instance_suffix(location)
        )
        candidate_locations = []
        for item in parsed_admissible:
            if item["action_type"] != "go_to":
                continue
            location = _raw_location_name(item)
            canonical_location = item["location"]
            if not location or location in visited_locations_raw or location in blocked_locations:
                continue
            candidate_locations.append((location, canonical_location))
        if not candidate_locations:
            for item in parsed_admissible:
                if item["action_type"] != "go_to":
                    continue
                location = _raw_location_name(item)
                canonical_location = item["location"]
                if not location or location in blocked_locations:
                    continue
                if canonical_location in {"cabinet", "drawer", "fridge", "microwave"} and location not in opened_receptacles_raw:
                    candidate_locations.append((location, canonical_location))
        if not candidate_locations:
            return None
        def search_rank(pair: Tuple[str, str]) -> Tuple[float, bool, str]:
            location, canonical_location = pair
            family = _strip_instance_suffix(canonical_location or location)
            rank = preferred_rank.get(canonical_location, preferred_rank.get(location, 10**6))
            if rank < 10**6 and family and visited_family_counts[family] >= 4:
                rank = 10**6 + visited_family_counts[family]
            return (
                rank,
                family in {"cabinet", "drawer", "fridge", "microwave"},
                location,
            )
        candidate_locations.sort(
            key=search_rank
        )
        return candidate_locations[0][0]

    def _instantiate_atomic_op(self, atomic_node: Dict, task_context: Dict[str, str], skill_node: Dict = None) -> Dict:
        action_type = atomic_node.get("action_type", "unknown")
        skill_arg_candidates = skill_node.get("arg_candidates", {}) if skill_node else {}
        args = {}
        for key, value in atomic_node.get("args", {}).items():
            resolved = _resolve_placeholder(value, task_context, skill_arg_candidates=skill_arg_candidates, arg_key=key)
            if not resolved and isinstance(value, str) and value.startswith("{") and value.endswith("}"):
                resolved = _infer_graph_slot_from_atomic(atomic_node, value[1:-1], key)
            args[key] = resolved
        if task_context.get("target_object") and action_type in {"take", "move", "heat", "cool", "clean", "examine"}:
            current_object = args.get("object", "")
            if current_object and not current_object.startswith("{"):
                args["object"] = task_context["target_object"]
        if action_type == "go_to":
            return {"text": f"go to {args.get('location', '').strip()}", "canonical": canonicalize_action_string(f"go to {args.get('location', '').strip()}")}
        if action_type == "open":
            return {"text": f"open {args.get('receptacle', '').strip()}", "canonical": canonicalize_action_string(f"open {args.get('receptacle', '').strip()}")}
        if action_type == "close":
            return {"text": f"close {args.get('receptacle', '').strip()}", "canonical": canonicalize_action_string(f"close {args.get('receptacle', '').strip()}")}
        if action_type == "take":
            return {"text": f"take {args.get('object', '').strip()} from {args.get('source', '').strip()}", "canonical": canonicalize_action_string(f"take {args.get('object', '').strip()} from {args.get('source', '').strip()}")}
        if action_type == "move":
            return {"text": f"move {args.get('object', '').strip()} to {args.get('destination', '').strip()}", "canonical": canonicalize_action_string(f"move {args.get('object', '').strip()} to {args.get('destination', '').strip()}")}
        if action_type == "use":
            return {"text": f"use {args.get('object', '').strip()}", "canonical": canonicalize_action_string(f"use {args.get('object', '').strip()}")}
        if action_type == "heat":
            return {"text": f"heat {args.get('object', '').strip()} with {args.get('tool', '').strip()}", "canonical": canonicalize_action_string(f"heat {args.get('object', '').strip()} with {args.get('tool', '').strip()}")}
        if action_type == "cool":
            return {"text": f"cool {args.get('object', '').strip()} with {args.get('tool', '').strip()}", "canonical": canonicalize_action_string(f"cool {args.get('object', '').strip()} with {args.get('tool', '').strip()}")}
        if action_type == "clean":
            return {"text": f"clean {args.get('object', '').strip()} with {args.get('tool', '').strip()}", "canonical": canonicalize_action_string(f"clean {args.get('object', '').strip()} with {args.get('tool', '').strip()}")}
        if action_type == "inventory":
            return {"text": "inventory", "canonical": "inventory"}
        if action_type == "look":
            return {"text": "look", "canonical": "look"}
        if action_type == "examine":
            return {"text": f"examine {args.get('object', '').strip()}", "canonical": canonicalize_action_string(f"examine {args.get('object', '').strip()}")}
        return {"text": atomic_node.get("normalized_action", "look"), "canonical": canonicalize_action_string(atomic_node.get("normalized_action", "look"))}

    def _find_best_action_match(self, desired_atomic: Dict, admissible_actions: List[str]) -> Optional[str]:
        parsed_admissible = _parse_admissible_actions(admissible_actions)
        text = str(desired_atomic.get("text", "") or "").lower()
        desired_parsed = _parse_admissible_actions([text])[0] if text else {}
        desired_slots = _parsed_action_slots(desired_parsed)
        desired_type = desired_parsed.get("action_type", "")
        if desired_type:
            best_direct: Optional[Tuple[float, str]] = None
            for item in parsed_admissible:
                if item.get("action_type") != desired_type:
                    continue
                matched_slots = 0
                rejected = False
                for key, expected in desired_slots.items():
                    if not _alfworld_slot_matches(expected, item.get(key, "")):
                        rejected = True
                        break
                    matched_slots += 1
                if rejected:
                    continue
                score = float(matched_slots) + 0.15 * _similarity(desired_parsed.get("canonical", ""), item.get("canonical", ""))
                if best_direct is None or score > best_direct[0]:
                    best_direct = (score, item["raw"])
            if best_direct is not None:
                return best_direct[1]

        canonical_map = _canonical_admissible_actions(admissible_actions)
        target = desired_atomic["canonical"]
        required_tokens = _parsed_slot_tokens(desired_parsed)
        best_action = None
        best_score = 0.0
        for action, canonical_action in canonical_map.items():
            if required_tokens and not all(token in canonical_action for token in required_tokens):
                continue
            score = _similarity(target, canonical_action)
            action_parsed = _parse_admissible_actions([action])[0]
            if desired_type and action_parsed.get("action_type") == desired_type:
                score += 0.25
            if target and target in canonical_action:
                score += 0.25
            if score > best_score:
                best_score = score
                best_action = action
        if best_score >= 0.82:
            return best_action
        return None

    def _precondition_repair_action(self, desired_atomic: Dict, admissible_actions: List[str]) -> Optional[str]:
        target = desired_atomic["text"]
        canonical_map = _canonical_admissible_actions(admissible_actions)

        def _find_open_action(target_object: str):
            target_canonical = canonicalize_action_string(f"open {target_object}")
            for action, canonical_action in canonical_map.items():
                if canonical_action.startswith("open") and target_object in canonical_action:
                    return action
            for action, canonical_action in canonical_map.items():
                if canonical_action == target_canonical:
                    return action
            return None

        if target.startswith("take ") and " from " in target:
            source = target.split(" from ", 1)[1].strip().lower()
            return _find_open_action(source)
        if target.startswith("heat ") and " with " in target:
            tool = target.split(" with ", 1)[1].strip().lower()
            return _find_open_action(tool)
        if target.startswith("cool ") and " with " in target:
            tool = target.split(" with ", 1)[1].strip().lower()
            return _find_open_action(tool)
        return None

    def _rank_alfworld_actions(self, task_context: Dict[str, str], admissible_actions: List[str], plan_state: Dict) -> List[Tuple[float, str]]:
        parsed = _parse_admissible_actions(admissible_actions)
        recent_actions = [canonicalize_action_string(action) for action in plan_state.get("recent_actions", [])[-4:]]
        current_location = canonicalize_action_string(plan_state.get("current_location", ""))
        opened = set(plan_state.get("opened_receptacles", []))
        current_states = self._alfworld_state_features(task_context, plan_state)
        context_values = [
            canonicalize_action_string(str(value))
            for value in task_context.values()
            if isinstance(value, str) and len(canonicalize_action_string(str(value))) > 1
        ]
        context_values = [value for value in context_values if not value.isdigit()]

        scored = []
        for item in parsed:
            raw = item["raw"]
            score = 0.0
            canonical = canonicalize_action_string(raw)
            action_prestates, action_poststates = _atomic_state_predicates("alfworld", item["action_type"])
            score += 0.55 * self._state_match_ratio(action_prestates, current_states)
            new_poststates = set(action_poststates) - current_states
            if new_poststates:
                score += 0.25 * (len(new_poststates) / max(1, len(set(action_poststates))))
            action_slots = _parsed_action_slots(item)
            if action_slots and context_values:
                slot_hits = 0
                for slot_value in action_slots.values():
                    if any(_alfworld_slot_matches(context_value, slot_value) for context_value in context_values):
                        slot_hits += 1
                score += 0.65 * (slot_hits / max(1, len(action_slots)))
            if canonical in recent_actions:
                score -= 1.25
            if current_location and item["action_type"] == "go_to" and current_location == item["location"]:
                score -= 1.5
            if item["action_type"] == "open" and item["location"] in opened:
                score -= 1.25
            scored.append((score, raw))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return scored

    def _planned_process_action(self, plan_state: Dict) -> str:
        for item in plan_state.get("plan", []):
            if item.get("type") != "skill":
                continue
            skill_node = self.graph.nodes.get(item["id"], {})
            for op_id in skill_node.get("core_ops", []):
                if op_id not in self.graph.nodes:
                    continue
                action_type = self.graph.nodes[op_id].get("action_type", "")
                if action_type in {"heat", "cool", "clean"}:
                    return action_type
        return ""

    def _planned_tool_bindings(self, plan_state: Dict) -> Dict[str, List[str]]:
        bindings: Dict[str, List[str]] = {}
        for item in plan_state.get("plan", []):
            if item.get("type") != "skill" or item.get("id") not in self.graph.nodes:
                continue
            skill_node = self.graph.nodes[item["id"]]
            for op_id in skill_node.get("core_ops", []) or []:
                atomic_node = self.graph.nodes.get(op_id, {})
                action_type = atomic_node.get("action_type", "")
                if action_type not in {"heat", "cool", "clean"}:
                    continue
                slot_key = f"{action_type}_tool"
                for raw_arg in atomic_node.get("args", {}).values():
                    if isinstance(raw_arg, str) and raw_arg == "{" + slot_key + "}":
                        value = _infer_graph_slot_from_atomic(atomic_node, slot_key, "tool")
                        if value and value not in bindings.setdefault(slot_key, []):
                            bindings[slot_key].append(value)
        return bindings

    @staticmethod
    def _reject_alfworld_graph_match(
        task_context: Dict[str, str],
        matched_item: Dict[str, str],
        plan_state: Dict,
        holding_target: bool,
    ) -> bool:
        object_count = int(task_context.get("object_count", "1") or "1")
        if object_count <= 1:
            return False
        delivered_count = int(plan_state.get("delivered_count", 0))
        if delivered_count <= 0:
            return False
        target_object = canonicalize_action_string(task_context.get("target_object", ""))
        target_receptacle = canonicalize_action_string(task_context.get("target_receptacle", ""))
        if (
            matched_item["action_type"] == "take"
            and _alfworld_slot_matches(target_object, matched_item["object"])
            and _alfworld_slot_matches(target_receptacle, matched_item["source"])
        ):
            return True
        if matched_item["action_type"] == "go_to" and not holding_target:
            return True
        return False

    def _generic_alfworld_state_action(
        self,
        task_context: Dict[str, str],
        parsed_admissible: List[Dict],
        plan_state: Dict,
        candidate: Optional[Dict],
        execution_candidates: List[Dict],
        cursor: int,
    ) -> Optional[Dict]:
        target_object = canonicalize_action_string(task_context.get("target_object", ""))
        target_receptacle = canonicalize_action_string(task_context.get("target_receptacle", ""))
        toggle_object = canonicalize_action_string(task_context.get("toggle_object", ""))
        process_action = self._planned_process_action(plan_state)
        object_count = int(task_context.get("object_count", "1") or "1")
        delivered_count = int(plan_state.get("delivered_count", 0))
        current_location = plan_state.get("current_location", "")
        current_location_raw = plan_state.get("current_location_raw", "")
        selected_target_location_raw = plan_state.get("selected_target_location_raw", "")
        visited_locations_raw = set(plan_state.get("visited_locations_raw", []))
        opened_receptacles_raw = set(plan_state.get("opened_receptacles_raw", []))
        holding_target = bool(plan_state.get("holding_target", False))
        used_toggle = self._toggle_effective_for_target(plan_state)
        processed_count = int(plan_state.get("processed_count", 0))
        take_items = [
            item for item in parsed_admissible
            if item["action_type"] == "take" and _alfworld_slot_matches(target_object, item["object"])
        ]
        toggle_items = [
            item for item in parsed_admissible
            if item["action_type"] == "use" and _alfworld_slot_matches(toggle_object, item["object"])
        ]

        def _match_goal(item: Dict, decision_type: str) -> Dict:
            return {
                "action": item["raw"],
                "decision_type": decision_type,
                "candidate": candidate,
                "advance_to_cursor": self._advance_cursor_after_action(execution_candidates, cursor, item["raw"]),
            }

        graph_action_type = ""
        if candidate:
            desired = candidate.get("instantiated", {}) or {}
            desired_text = str(desired.get("text") or desired.get("canonical") or "")
            parsed_desired = _parse_admissible_actions([desired_text])
            graph_action_type = parsed_desired[0].get("action_type", "") if parsed_desired else ""

        def _usable_target_source(raw_source: str, remaining: int) -> bool:
            if int(remaining) <= 0:
                return False
            if canonicalize_action_string(raw_source) != target_receptacle:
                return True
            first_visited = next(
                (
                    str(location).lower().strip()
                    for location in plan_state.get("visited_locations_raw", [])
                    if str(location).strip()
                ),
                "",
            )
            if first_visited and str(raw_source).lower().strip() == first_visited:
                return False
            return bool(process_action and processed_count <= 0)

        known_target_sources = {
            raw_source.lower(): int(remaining)
            for raw_source, remaining in (plan_state.get("known_target_sources", {}) or {}).items()
            if _usable_target_source(raw_source, int(remaining))
        }
        for raw_source in self._visible_slot_location_candidates(plan_state, "target_object"):
            if _usable_target_source(raw_source, 1):
                known_target_sources[raw_source] = max(known_target_sources.get(raw_source, 0), 1)

        if not holding_target:
            recent_actions = [canonicalize_action_string(action) for action in plan_state.get("recent_actions", [])[-4:]]
            if current_location_raw and known_target_sources.get(current_location_raw, 0) > 0:
                for item in take_items:
                    if _raw_location_name(item) == current_location_raw:
                        return _match_goal(item, "state_take_observed_slot")
            for item in take_items:
                if (
                    object_count > 1
                    and delivered_count > 0
                    and _alfworld_slot_matches(target_receptacle, item["source"])
                ):
                    continue
                if item["raw"].lower() not in [action.lower() for action in plan_state.get("recent_actions", [])[-3:]]:
                    return _match_goal(item, "state_take_visible_target")
            for raw_source, _ in sorted(known_target_sources.items(), key=lambda item: (-item[1], item[0])):
                if raw_source == current_location_raw:
                    continue
                nav_exact = self._navigation_action_exact(parsed_admissible, raw_source)
                if nav_exact and canonicalize_action_string(nav_exact) not in recent_actions:
                    return {"action": nav_exact, "decision_type": "state_go_observed_slot", "candidate": candidate}
            source_navigation = self._target_search_action(
                parsed_admissible,
                task_context,
                plan_state,
                preferred_locations=self._plan_location_candidates(task_context, plan_state, candidate=candidate),
            )
            if source_navigation is not None:
                matched_source_move, searched_source = source_navigation
                return {
                    "action": matched_source_move,
                    "decision_type": "state_search_required_object",
                    "candidate": candidate,
                    "searched_source": searched_source,
                }
            return None

        if toggle_object:
            if not used_toggle and toggle_items:
                return _match_goal(toggle_items[0], "state_apply_available_toggle")
            if not used_toggle:
                recent_actions = [canonicalize_action_string(action) for action in plan_state.get("recent_actions", [])[-4:]]
                for raw_location in self._visible_slot_location_candidates(plan_state, "toggle_object"):
                    if raw_location == current_location_raw:
                        continue
                    nav_exact = self._navigation_action_exact(parsed_admissible, raw_location)
                    if nav_exact and canonicalize_action_string(nav_exact) not in recent_actions:
                        return {"action": nav_exact, "decision_type": "state_go_observed_toggle", "candidate": candidate}
                if self._grounded_recent_stuck(plan_state) or graph_action_type in {"use", "go_to", "open", "look"}:
                    toggle_navigation = self._target_search_action(
                        parsed_admissible,
                        task_context,
                        plan_state,
                        preferred_locations=self._plan_location_candidates(
                            task_context,
                            plan_state,
                            candidate=candidate,
                            slot_key="toggle_object",
                        ),
                    )
                    if toggle_navigation is not None:
                        matched_toggle_move, searched_source = toggle_navigation
                        return {
                            "action": matched_toggle_move,
                            "decision_type": "state_search_required_slot",
                            "candidate": candidate,
                            "searched_source": searched_source,
                        }
            if used_toggle:
                for item in parsed_admissible:
                    if item["action_type"] == "examine" and _alfworld_slot_matches(target_object, item["object"]):
                        if [a.lower() for a in plan_state.get("recent_actions", [])[-3:]].count(item["raw"].lower()) < 2:
                            return _match_goal(item, "state_observe_target")
                for item in parsed_admissible:
                    if item["action_type"] == "look":
                        return {"action": item["raw"], "decision_type": "state_observe_target", "candidate": candidate}

        if target_receptacle and holding_target and (not process_action or processed_count > 0):
            if selected_target_location_raw:
                selected_target = selected_target_location_raw.lower()
                if current_location_raw != selected_target:
                    nav_exact = self._navigation_action_exact(parsed_admissible, selected_target)
                    if nav_exact:
                        return {"action": nav_exact, "decision_type": "state_go_target_container", "candidate": candidate}
            if _alfworld_slot_matches(target_receptacle, current_location):
                open_target = None
                if current_location_raw and current_location_raw not in opened_receptacles_raw:
                    open_target = self._open_action_exact(parsed_admissible, current_location_raw)
                if open_target is None:
                    open_target = self._open_action(parsed_admissible, target_receptacle)
                if open_target:
                    return {"action": open_target, "decision_type": "state_open_target_container", "candidate": candidate}
            for item in parsed_admissible:
                if (
                    item["action_type"] == "move"
                    and _alfworld_slot_matches(target_object, item["object"])
                    and _alfworld_slot_matches(target_receptacle, item["destination"])
                ):
                    if selected_target_location_raw and _raw_move_destination_name(item) != selected_target_location_raw.lower():
                        continue
                    return _match_goal(item, "state_place_target")
            for item in parsed_admissible:
                if item["action_type"] == "go_to" and target_receptacle and target_receptacle in item["location"]:
                    raw_target = item["raw"][len("go to "):].strip().lower()
                    if raw_target != current_location_raw and raw_target not in visited_locations_raw:
                        return {"action": item["raw"], "decision_type": "state_go_target_container", "candidate": candidate}
            nav_action = self._navigation_action(parsed_admissible, target_receptacle)
            if nav_action:
                return {"action": nav_action, "decision_type": "state_go_target_container", "candidate": candidate}

        return None

    def _alfworld_graph_match_action(
        self,
        desired_atomic: Optional[Dict],
        admissible_actions: List[str],
        execution_candidates: List[Dict],
        cursor: int,
        candidate: Optional[Dict],
        task_context: Dict[str, str],
        plan_state: Dict,
        holding_target: bool,
    ) -> Optional[Dict]:
        if desired_atomic is None:
            return None
        matched = self._find_best_action_match(desired_atomic, admissible_actions)
        if matched:
            matched_item = _parse_admissible_actions([matched])[0]
            if self._reject_alfworld_graph_match(task_context, matched_item, plan_state, holding_target):
                matched = None
        if not matched:
            return None
        return {
            "action": matched,
            "decision_type": "graph_match",
            "candidate": candidate,
            "advance_to_cursor": self._advance_cursor_after_action(execution_candidates, cursor, matched),
        }

    def _grounded_alfworld_candidates(
        self,
        task_description: str,
        admissible_actions: List[str],
        plan_state: Dict,
    ) -> Tuple[List[Dict], Dict]:
        task_context = parse_alfworld_goal(task_description)
        tool_bindings = self._planned_tool_bindings(plan_state)
        for key, values in tool_bindings.items():
            if values and not task_context.get(key):
                task_context[key] = values[0]
        parsed_admissible = _parse_admissible_actions(admissible_actions)
        target_object = canonicalize_action_string(task_context.get("target_object", ""))
        inferred_holding_target = any(
            _alfworld_slot_matches(target_object, item["object"]) and item["action_type"] in {"move", "heat", "cool", "clean", "examine"}
            for item in parsed_admissible
        )
        holding_target = plan_state.get("holding_target", False) or inferred_holding_target
        ranked_actions = self._rank_alfworld_actions(task_context, admissible_actions, plan_state)
        execution_candidates = self._flatten_execution_candidates(task_context, plan_state)
        cursor = int(plan_state.get("cursor", 0))
        cursor = self._skip_satisfied_alfworld_virtual_cursor(execution_candidates, cursor)
        if cursor >= len(execution_candidates):
            cursor = max(0, len(execution_candidates) - 1)
        candidate = execution_candidates[cursor] if execution_candidates else None
        desired_atomic = candidate["instantiated"] if candidate else None
        candidates: List[Dict] = []

        def add(action: Optional[str], mode: str, reason: str, payload: Optional[Dict] = None) -> None:
            if not action:
                return
            item = {
                "action": action,
                "mode": mode,
                "reason": reason,
                "candidate": candidate,
                "node_id": candidate.get("node_id", "") if candidate else "",
                "source_skill": candidate.get("source_skill", "") if candidate else "",
            }
            if payload:
                item.update(payload)
            candidates.append(item)

        graph_action_type = ""
        if desired_atomic is not None:
            desired_text = str(desired_atomic.get("text") or desired_atomic.get("canonical") or "")
            parsed_desired = _parse_admissible_actions([desired_text])
            graph_action_type = parsed_desired[0].get("action_type", "") if parsed_desired else ""

        state_guided = self._generic_alfworld_state_action(
            task_context=task_context,
            parsed_admissible=parsed_admissible,
            plan_state=plan_state,
            candidate=candidate,
            execution_candidates=execution_candidates,
            cursor=cursor,
        )
        state_guided_is_gated = False
        if state_guided is not None:
            parsed_state_action = _parse_admissible_actions([state_guided["action"]])
            state_guided["state_action_type"] = parsed_state_action[0].get("action_type", "") if parsed_state_action else ""
            state_guided["graph_action_type"] = graph_action_type
            gated_state_decisions = {
                "state_take_observed_slot",
                "state_take_visible_target",
                "state_go_observed_slot",
                "state_apply_available_toggle",
                "state_go_observed_toggle",
                "state_search_required_slot",
                "state_observe_target",
            }
            process_action = self._planned_process_action(plan_state)
            if not process_action or graph_action_type == "move" or self._grounded_recent_stuck(plan_state):
                gated_state_decisions.add("state_place_target")
            if graph_action_type in {"move", "go_to", "open", ""} or self._grounded_recent_stuck(plan_state):
                gated_state_decisions.update({"state_go_target_container", "state_open_target_container"})
            state_guided_is_gated = state_guided.get("decision_type") in gated_state_decisions
            delivery_state_decisions = {
                "state_go_target_container",
                "state_open_target_container",
                "state_place_target",
            }
            object_count = int(task_context.get("object_count", "1") or "1")
            nonprocess_delivery_state = state_guided.get("decision_type") in delivery_state_decisions
            delivered_count = int(plan_state.get("delivered_count", 0) or 0)
            holding_for_delivery = bool(plan_state.get("holding_target", False))
            nonprocess_delivery_ready = (
                state_guided.get("decision_type") == "state_place_target"
                or (holding_for_delivery and state_guided.get("decision_type") == "state_open_target_container")
                or (delivered_count > 0 and state_guided.get("decision_type") == "state_go_target_container")
            )
            allow_nonprocess_state_shortcut = (
                not process_action
                and not (object_count > 1 and nonprocess_delivery_state and not nonprocess_delivery_ready)
            )
            state_action_type = state_guided.get("state_action_type", "")
            subgraph_stats = plan_state.get("subgraph_stats", {}) or {}
            expanded_atomic_nodes = int(subgraph_stats.get("expanded_atomic_nodes", 0) or 0)
            seed_atomic_nodes = int(subgraph_stats.get("seed_atomic_nodes", 0) or 0)
            has_expanded_atomic_support = (
                expanded_atomic_nodes >= 12
                and expanded_atomic_nodes >= seed_atomic_nodes + 5
            )
            process_state_aligned_with_graph = (
                bool(process_action)
                and state_guided.get("decision_type") not in delivery_state_decisions
                and state_action_type
                and state_action_type == graph_action_type
                and has_expanded_atomic_support
            )
            allow_process_state_shortcut = process_state_aligned_with_graph
            if state_guided_is_gated and (allow_nonprocess_state_shortcut or allow_process_state_shortcut):
                add(state_guided["action"], "execute_atomic", "ledger state candidate", state_guided)
                metadata = {
                    "task_context": task_context,
                    "execution_candidates": execution_candidates,
                    "cursor": cursor,
                    "candidate": candidate,
                    "desired_atomic": desired_atomic,
                    "ranked_actions": ranked_actions,
                    "active_skill_id": candidate.get("source_skill", "") if candidate else "",
                    "active_atomic_id": candidate.get("node_id", "") if candidate else "",
                }
                return self._grounded_candidate_items(candidates), metadata

        if desired_atomic is not None:
            graph_match = self._alfworld_graph_match_action(
                desired_atomic=desired_atomic,
                admissible_actions=admissible_actions,
                execution_candidates=execution_candidates,
                cursor=cursor,
                candidate=candidate,
                task_context=task_context,
                plan_state=plan_state,
                holding_target=holding_target,
            )
            if graph_match is not None:
                mode = "insert_support" if candidate and candidate.get("candidate_role") == "support" else "continue_skill"
                add(graph_match["action"], mode, "next active HiSkill atomic op", graph_match)
            repair_action = self._precondition_repair_action(desired_atomic, admissible_actions)
            add(repair_action, "insert_support", "precondition repair from graph atomic op")
            if desired_atomic["text"].startswith("take ") and " from " in desired_atomic["text"] and candidate is not None:
                skill_node = candidate.get("source_skill_node") or {}
                visited_sources = set(plan_state.get("visited_sources", []))
                visited_locations_raw = set(plan_state.get("visited_locations_raw", []))
                current_location_raw = plan_state.get("current_location_raw", "")
                opened_receptacles_raw = set(plan_state.get("opened_receptacles_raw", []))
                source_candidates = self._plan_source_candidates(task_context, skill_node, plan_state=plan_state)
                if current_location_raw and current_location_raw not in opened_receptacles_raw:
                    open_current = self._open_action_exact(parsed_admissible, current_location_raw)
                    if open_current and any(_alfworld_slot_matches(source, current_location_raw) for source in source_candidates):
                        add(
                            open_current,
                            "insert_support",
                            "open candidate source for graph take precondition",
                            {
                                "candidate": candidate,
                                "node_id": candidate.get("node_id", ""),
                                "source_skill": candidate.get("source_skill", ""),
                            },
                        )
                    elif open_current and not any(action.lower() == open_current.lower() for action in plan_state.get("recent_actions", [])[-3:]):
                        add(
                            open_current,
                            "insert_support",
                            "open current evidence location for graph take precondition",
                            {
                                "candidate": candidate,
                                "node_id": candidate.get("node_id", ""),
                                "source_skill": candidate.get("source_skill", ""),
                            },
                        )
                source_navigation = self._next_source_navigation(
                    parsed_admissible,
                    source_candidates,
                    visited_sources,
                    visited_locations_raw,
                    recent_locations_raw={
                        canonicalize_action_string(action[len("go to "):])
                        for action in plan_state.get("recent_actions", [])[-4:]
                        if action.startswith("go to ")
                    },
                )
                if source_navigation is not None:
                    matched_source_move, searched_source = source_navigation
                    add(
                        matched_source_move,
                        "insert_support",
                        "navigate to candidate source for graph take precondition",
                        {
                            "candidate": candidate,
                            "node_id": candidate.get("node_id", ""),
                            "source_skill": candidate.get("source_skill", ""),
                            "searched_source": searched_source,
                        },
                    )
                else:
                    broad_search = self._target_search_action(
                        parsed_admissible,
                        task_context,
                        plan_state,
                        preferred_locations=source_candidates,
                    )
                    if broad_search is not None:
                        matched_source_move, searched_source = broad_search
                        add(
                            matched_source_move,
                            "insert_support",
                            "expand target search after graph source candidates",
                            {
                                "candidate": candidate,
                                "node_id": candidate.get("node_id", ""),
                                "source_skill": candidate.get("source_skill", ""),
                                "searched_source": searched_source,
                            },
                        )

        if self.use_graph_edges and candidate is not None:
            edge_nodes: List[Tuple[str, Dict]] = []
            current_states = self._alfworld_state_features(task_context, plan_state)
            source_skill_node = candidate.get("source_skill_node") or {}
            support_needed = (
                candidate.get("candidate_role") == "core"
                and self._grounded_state_match_ratio(source_skill_node.get("prestates", []), current_states) < 0.5
            )
            recovery_needed = self._grounded_recent_stuck(plan_state)
            if support_needed:
                edge_nodes.extend(("insert_support", node) for node in self._grounded_subgraph_neighbors(plan_state, candidate["node_id"], "supports", direction="in", node_type="atomic"))
                if candidate.get("source_skill"):
                    edge_nodes.extend(("insert_support", node) for node in self._grounded_subgraph_neighbors(plan_state, candidate["source_skill"], "supports", direction="in", node_type="atomic"))
                    edge_nodes.extend(("insert_support", node) for node in self._grounded_subgraph_neighbors(plan_state, candidate["source_skill"], "supports", direction="out", node_type="atomic"))
            if recovery_needed:
                edge_nodes.extend(("switch_recovery", node) for node in self._grounded_subgraph_neighbors(plan_state, candidate["node_id"], "recovers_with", direction="out"))
            if candidate.get("source_skill"):
                if recovery_needed:
                    edge_nodes.extend(("switch_recovery", node) for node in self._grounded_subgraph_neighbors(plan_state, candidate["source_skill"], "recovers_with", direction="out"))
                if cursor >= len(execution_candidates) - 1 or not candidate.get("source_skill_node"):
                    edge_nodes.extend(("execute_atomic", node) for node in self._grounded_subgraph_neighbors(plan_state, candidate["source_skill"], "can_follow", direction="out", node_type="skill"))
                    edge_nodes.extend(("execute_atomic", node) for node in self._grounded_subgraph_neighbors(plan_state, candidate["source_skill"], "compatible_with", direction="out", node_type="skill"))
            for mode, neighbor in edge_nodes[:8]:
                action_payload = self._edge_neighbor_action(
                    neighbor,
                    task_context,
                    admissible_actions,
                    plan_state,
                    candidate,
                    "graph_edge_candidate",
                )
                if action_payload:
                    add(
                        action_payload["action"],
                        mode,
                        f"{mode} via {neighbor.get('node_id', '')}",
                        {
                            "node_id": neighbor.get("node_id", ""),
                            "source_skill": neighbor.get("node_id", "") if neighbor.get("node_type") == "skill" else (candidate.get("source_skill", "") if candidate else ""),
                            "edge_type": "supports" if mode == "insert_support" else ("recovers_with" if mode == "switch_recovery" else "can_follow/compatible_with"),
                        },
                    )

        if state_guided is not None:
            state_mode = "insert_support" if state_guided_is_gated and candidates else "execute_atomic"
            add(state_guided["action"], state_mode, "ledger state candidate", state_guided)

        if not candidates or self._grounded_recent_stuck(plan_state):
            for score, action in ranked_actions[:4]:
                add(
                    action,
                    "fallback",
                    f"ranked admissible fallback score={score:.2f}",
                    {"candidate": None, "node_id": "", "source_skill": ""},
                )
            for action in admissible_actions[:8]:
                add(action, "fallback", "admissible fallback")

        metadata = {
            "task_context": task_context,
            "execution_candidates": execution_candidates,
            "cursor": cursor,
            "candidate": candidate,
            "desired_atomic": desired_atomic,
            "ranked_actions": ranked_actions,
            "active_skill_id": candidate.get("source_skill", "") if candidate else "",
            "active_atomic_id": candidate.get("node_id", "") if candidate else "",
        }
        return self._grounded_candidate_items(candidates), metadata

    def choose_action(self, task_description: str, observation: str, admissible_actions: List[str], plan_state: Dict) -> Dict:
        self._maybe_refresh_skill_selection(task_description, observation, plan_state)
        candidates, metadata = self._grounded_alfworld_candidates(task_description, admissible_actions, plan_state)
        fallback_action = candidates[0]["action"] if candidates else (admissible_actions[0] if admissible_actions else "look")
        decision = self._grounded_llm_decision(
            env_name="alfworld",
            task_description=task_description,
            observation=observation,
            ledger=plan_state,
            candidates=candidates,
            active_skill_id=metadata.get("active_skill_id", ""),
            active_atomic_id=metadata.get("active_atomic_id", ""),
            valid_actions=admissible_actions,
            fallback_action=fallback_action,
            extra_context=self._build_alfworld_state_summary(task_description, observation, plan_state),
        )
        if decision is not None:
            selected = decision.get("grounded_candidate", {}) or {}
            cursor_update = self._grounded_cursor_update(
                selected,
                metadata.get("execution_candidates", []),
                metadata.get("cursor", 0),
                decision["action"],
            )
            if cursor_update is not None:
                decision["advance_to_cursor"] = cursor_update
            decision["candidate"] = selected.get("candidate") or metadata.get("candidate")
            if selected.get("searched_source"):
                decision["searched_source"] = selected["searched_source"]
            return decision
        fallback_decision = self._grounded_candidate_fallback(candidates, valid_actions=admissible_actions, default_action="look")
        selected = fallback_decision.get("grounded_candidate", {}) or {}
        cursor_update = self._grounded_cursor_update(
            selected,
            metadata.get("execution_candidates", []),
            metadata.get("cursor", 0),
            fallback_decision["action"],
        )
        if cursor_update is not None:
            fallback_decision["advance_to_cursor"] = cursor_update
        fallback_decision["candidate"] = selected.get("candidate") or metadata.get("candidate")
        if selected.get("searched_source"):
            fallback_decision["searched_source"] = selected["searched_source"]
        return fallback_decision

class WebshopSkillGraphAgent(GroundedActionMixin):
    BUY_TARGET = "buy now"
    BACK_TARGET = "back to search"
    PREV_TARGET = "< prev"
    NEXT_TARGET = "next >"
    INSPECT_TARGETS = ("features", "description", "reviews")
    NAV_TARGETS = (BACK_TARGET, PREV_TARGET, NEXT_TARGET)
    BUY_ACTION = "click[buy now]"
    BACK_ACTION = "click[back to search]"
    INSPECT_ACTIONS = {"click[features]", "click[description]", "click[reviews]"}
    NAV_ACTIONS = {"click[back to search]", "click[< prev]", "click[next >]"}
    NON_OPTION_CLICK_TARGETS = {"buy now", "back to search", "< prev", "next >", "description", "features", "reviews"}

    def __init__(
        self,
        graph: nx.DiGraph,
        llm: OpenAILLM,
        top_k_skills: int = 6,
        max_llm_calls_per_episode: int = 6,
        catalog_entries: Optional[List[Dict[str, str]]] = None,
        use_graph_edges: bool = True,
    ):
        self.graph = graph
        self.llm = llm
        self.top_k_skills = top_k_skills
        self.max_llm_calls_per_episode = max_llm_calls_per_episode
        self.max_llm_fallback_per_episode = max_llm_calls_per_episode
        self.max_grounded_llm_calls_per_episode = min(1, max_llm_calls_per_episode)
        self.grounded_llm_policy = self._normalize_grounded_llm_policy(
            os.environ.get("SKILLGRAPH_WEBSHOP_GROUNDED_POLICY", "auto")
        )
        self.catalog_entries = self._prepare_catalog_entries(catalog_entries or [])
        self.catalog_entries_by_asin = {
            entry["asin"]: entry
            for entry in self.catalog_entries
            if entry.get("asin")
        }
        self.catalog_token_df = self._build_catalog_token_df(self.catalog_entries)
        self.catalog_size = max(1, len(self.catalog_entries))
        self.use_graph_edges = use_graph_edges
        self.webshop_corpus_stopwords = self._build_webshop_corpus_stopwords()
        self.webshop_query_token_df = self._build_webshop_query_token_df()
        self.webshop_catalog_ngram_df = self._build_webshop_catalog_ngram_df()
        self.product_phrase_lexicon = self._build_product_phrase_lexicon()

    _BASE_WEBSHOP_STOPWORDS = {
        "a", "an", "and", "for", "from", "in", "me", "of", "or", "the", "to", "with",
        "find", "price", "query", "product", "products", "constraint", "constraints",
        "color_constraint", "size_constraint", "price_constraint",
    }

    def _build_webshop_corpus_stopwords(self) -> set[str]:
        token_df = Counter()
        documents = []
        for entry in self.catalog_entries:
            documents.append(
                " ".join(
                    part for part in [
                        entry.get("title_norm", ""),
                        entry.get("query_norm", ""),
                        entry.get("category_norm", ""),
                        entry.get("attributes_text", ""),
                    ] if part
                )
            )
        for _, node in self.graph.nodes(data=True):
            if node.get("env_name") != "webshop":
                continue
            documents.append(
                " ".join(
                    str(part)
                    for part in [
                        node.get("task_type", ""),
                        node.get("page_stage", ""),
                        " ".join(node.get("constraint_tags", []) or []),
                        " ".join(node.get("query_examples", [])[:6]) if isinstance(node.get("query_examples", []), list) else "",
                        " ".join(node.get("action_examples", [])[:6]) if isinstance(node.get("action_examples", []), list) else "",
                    ]
                    if part
                )
            )
        for document in documents:
            tokens = set(canonicalize_action_string(document).split())
            for token in tokens:
                if len(token) <= 2 or re.search(r"\d", token):
                    token_df[token] += 1
        doc_count = max(1, len(documents))
        stopwords = set(self._BASE_WEBSHOP_STOPWORDS)
        for token, df in token_df.items():
            if len(token) <= 2:
                stopwords.add(token)
                continue
            if df / doc_count >= 0.18 and self._catalog_token_specificity(token) <= 1.35:
                stopwords.add(token)
        return stopwords

    def _phrase_stopwords(self) -> set[str]:
        return set(self.webshop_corpus_stopwords)

    def _webshop_informative_tokens(self, text: str, blocked: Iterable[str] = ()) -> List[str]:
        blocked_tokens = set(blocked) | self._phrase_stopwords()
        tokens = []
        for token in canonicalize_action_string(text).split():
            if len(token) <= 2 or token in blocked_tokens or re.fullmatch(r"\d+(?:\.\d+)?", token):
                continue
            tokens.append(token)
        return tokens

    @staticmethod
    def _weighted_mean(values: Iterable[Tuple[float, float]], default: float = 0.0) -> float:
        total_weight = 0.0
        total = 0.0
        for value, weight in values:
            weight = max(0.0, float(weight or 0.0))
            if weight <= 0.0:
                continue
            total += float(value or 0.0) * weight
            total_weight += weight
        return total / total_weight if total_weight > 0.0 else default

    def _evidence_score(
        self,
        values: Iterable[Tuple[float, float]],
        scale: float = 1.0,
        penalties: Iterable[float] = (),
        penalty_scale: float = 1.0,
        offset: float = 0.0,
        default: float = 0.0,
    ) -> float:
        return scale * self._weighted_mean(values, default=default) - penalty_scale * sum(penalties) + offset

    def _phrase_alignment_score(self, target_phrase: str, candidate_text: str, blocked: Iterable[str] = ()) -> float:
        target_norm = canonicalize_action_string(target_phrase)
        candidate_norm = canonicalize_action_string(candidate_text)
        if not target_norm:
            return 0.0
        if not candidate_norm:
            return -1.0
        if target_norm in candidate_norm:
            return 1.0
        blocked_tokens = set(blocked) | self._phrase_stopwords()
        target_weights: Dict[str, float] = {}
        for token in target_norm.split():
            if len(token) <= 2 or token in blocked_tokens or re.fullmatch(r"\d+(?:\.\d+)?", token):
                continue
            stem = _light_token_stem(token)
            if stem:
                target_weights[stem] = max(target_weights.get(stem, 0.0), self._catalog_token_specificity(token))
        if not target_weights:
            return 0.0
        candidate_stems = {
            _light_token_stem(token)
            for token in candidate_norm.split()
            if token
        }
        matched_weight = sum(weight for stem, weight in target_weights.items() if stem in candidate_stems)
        coverage = matched_weight / max(1e-6, sum(target_weights.values()))
        if len(target_weights) == 1:
            return 0.35 if coverage > 0.0 else -0.5
        return max(-1.0, min(1.0, 2.0 * coverage - 1.0))

    def _build_webshop_query_token_df(self) -> Dict[str, int]:
        token_df: Dict[str, int] = {}
        docs = []
        for _, node in self.graph.nodes(data=True):
            if node.get("env_name") != "webshop" or node.get("node_type") != "skill":
                continue
            examples = []
            examples.extend(node.get("query_examples", [])[:8] if isinstance(node.get("query_examples", []), list) else [])
            examples.extend(
                action.split("search|query=", 1)[1]
                for action in (node.get("action_examples", [])[:8] if isinstance(node.get("action_examples", []), list) else [])
                if isinstance(action, str) and action.startswith("search|query=")
            )
            docs.extend(canonicalize_action_string(example) for example in examples if example)
        for doc in docs:
            for token in set(doc.split()):
                if token:
                    token_df[token] = token_df.get(token, 0) + 1
        return token_df

    def _build_webshop_catalog_ngram_df(self, max_n: int = 5) -> Dict[str, Dict[str, int]]:
        title_df: Dict[str, int] = {}
        query_df: Dict[str, int] = {}

        def add_ngrams(counter: Dict[str, int], tokens: List[str]) -> None:
            seen = set()
            for n in range(2, max_n + 1):
                for start in range(0, max(0, len(tokens) - n + 1)):
                    phrase = " ".join(tokens[start:start + n]).strip()
                    if phrase:
                        seen.add(phrase)
            for phrase in seen:
                counter[phrase] = counter.get(phrase, 0) + 1

        for entry in self.catalog_entries:
            title_tokens = [token for token in (entry.get("title_tokens", []) or []) if token]
            query_tokens = [token for token in entry.get("query_norm", "").split() if token]
            add_ngrams(title_df, title_tokens)
            add_ngrams(query_df, query_tokens)
        return {"title": title_df, "query": query_df}

    def _build_product_phrase_lexicon(self) -> List[str]:
        counter = Counter()
        sources: List[str] = []
        for _, node in self.graph.nodes(data=True):
            if node.get("node_type") != "skill":
                continue
            sources.extend(node.get("query_examples", [])[:6])
        for query in sources:
            normalized = canonicalize_action_string(query)
            tokens = self._webshop_informative_tokens(normalized)
            for n in range(1, 5):
                for start in range(0, max(0, len(tokens) - n + 1)):
                    phrase = " ".join(tokens[start:start + n]).strip()
                    if not phrase:
                        continue
                    if len(phrase.split()) == 1 and len(phrase) <= 3:
                        continue
                    counter[phrase] += 1
        phrases = []
        for phrase, count in counter.most_common():
            if count < 2:
                continue
            if len(phrase.split()) == 1 and count < 4:
                continue
            phrases.append(phrase)
            if len(phrases) >= 400:
                break
        return phrases

    @staticmethod
    def _build_catalog_token_df(catalog_entries: List[Dict[str, str]]) -> Dict[str, int]:
        token_df: Dict[str, int] = {}
        for entry in catalog_entries:
            for token in entry.get("token_set", set()):
                token_df[token] = token_df.get(token, 0) + 1
        return token_df

    def _catalog_token_specificity(self, token: str) -> float:
        token = canonicalize_action_string(token)
        if not token:
            return 0.0
        df = self.catalog_token_df.get(token, 0)
        return math.log((self.catalog_size + 1) / (df + 1)) + 1.0

    def _resolved_product_phrase(self, task_context: Dict[str, str], task_description: str) -> str:
        stopwords = self._phrase_stopwords()
        fallback_raw = canonicalize_action_string(task_context.get("product_phrase", "")).strip()
        fallback_tokens = [token for token in fallback_raw.split() if token and token not in stopwords]
        fallback = " ".join(fallback_tokens).strip() or fallback_raw
        task_text = canonicalize_action_string(" ".join(part for part in [task_context.get("query", ""), task_description] if part))
        task_tokens = set(task_text.split())
        blocked_tokens = set()
        for source in [
            task_context.get("size", ""),
            task_context.get("color", ""),
            task_context.get("price_upper", ""),
            *list((task_context.get("attribute_constraints", {}) or {}).values()),
        ]:
            blocked_tokens.update(canonicalize_action_string(str(source)).split())
        blocked_tokens.update(token for token in task_tokens if re.fullmatch(r"\d+(?:\.\d+)?", token))
        fallback_token_set = set(fallback_tokens)
        best_phrase = fallback
        best_score = 0.7 if len(fallback.split()) >= 2 else (0.28 if fallback else 0.0)
        for phrase in self.product_phrase_lexicon:
            phrase_tokens = phrase.split()
            informative_tokens = [
                token
                for token in phrase_tokens
                if token not in stopwords and token not in blocked_tokens and not re.fullmatch(r"\d+(?:\.\d+)?", token)
            ]
            if not informative_tokens:
                continue
            blocked_count = sum(1 for token in phrase_tokens if token in blocked_tokens)
            if blocked_count and len(informative_tokens) < 2:
                continue
            if fallback_token_set and len(fallback_token_set) >= 2 and not (fallback_token_set & set(informative_tokens)):
                continue
            if len(fallback.split()) >= 2 and len(phrase_tokens) == 1:
                continue
            coverage = len(set(informative_tokens) & task_tokens) / max(1, len(set(informative_tokens)))
            specificity = sum(self._catalog_token_specificity(token) for token in set(informative_tokens)) / max(1, len(set(informative_tokens)))
            score = self._weighted_mean(
                [
                    (1.0 if phrase in task_text else lexical_overlap(task_text, phrase), 1.0),
                    (coverage, 0.9),
                    (min(1.0, len(phrase_tokens) / 4.0), 0.25),
                    (min(1.0, specificity / 4.0), 0.25),
                ]
            ) - min(1.0, blocked_count / max(1, len(phrase_tokens)))
            if score > best_score:
                best_score = score
                best_phrase = phrase
        return best_phrase or fallback

    def plan(self, task_description: str, current_observation: str = "") -> Dict:
        baseline_retrieved = retrieve_relevant_nodes_webshop(
            self.graph,
            task_description,
            current_observation=current_observation,
            top_k_skills=self.top_k_skills,
            use_graph_edges=False,
            embedding_client=self.llm,
        )
        baseline_plan = compose_plan_from_retrieval(self.graph, baseline_retrieved, use_graph_edges=False)
        if self.use_graph_edges:
            retrieved = retrieve_relevant_nodes_webshop(
                self.graph,
                task_description,
                current_observation=current_observation,
                top_k_skills=self.top_k_skills,
                use_graph_edges=True,
                embedding_client=self.llm,
            )
        else:
            retrieved = {
                "task_type": baseline_retrieved["task_type"],
                "task_context": dict(baseline_retrieved["task_context"]),
                "skills": [dict(skill) for skill in baseline_retrieved.get("skills", [])],
                "atomic_ops": [dict(atomic) for atomic in baseline_retrieved.get("atomic_ops", [])],
            }
        retrieved, selected_skill_ids = self._llm_select_skills_for_plan(task_description, current_observation, retrieved)
        merged_plan = self._merge_selected_skills_into_baseline_plan(
            baseline_plan["plan"],
            selected_skill_ids,
            retrieved,
        )
        return {
            "task_type": baseline_plan["task_type"],
            "task_context": baseline_plan["task_context"],
            "plan": merged_plan,
            "selected_skill_ids": selected_skill_ids,
            "retrieved_skills": [skill.get("node_id") for skill in retrieved.get("skills", [])],
            "retrieved_atomic_ops": [atomic.get("node_id") for atomic in retrieved.get("atomic_ops", [])],
            "subgraph_node_ids": retrieved.get("subgraph_node_ids", []),
            "subgraph_edges": retrieved.get("subgraph_edges", []),
        }

    def flush_cache(self):
        if hasattr(self.llm, "flush_cache"):
            self.llm.flush_cache()

    def _merge_selected_skills_into_baseline_plan(
        self,
        baseline_plan: List[Dict],
        selected_skill_ids: List[str],
        retrieved: Dict,
    ) -> List[Dict]:
        if not selected_skill_ids:
            return deepcopy(baseline_plan)
        plan_by_skill = {
            item["id"]: dict(item)
            for item in baseline_plan
            if item.get("type") == "skill"
        }
        baseline_skill_ids = [item["id"] for item in baseline_plan if item.get("type") == "skill"]
        replaced_skill_ids = set()
        if baseline_skill_ids and selected_skill_ids:
            if selected_skill_ids[0] != baseline_skill_ids[0]:
                replaced_skill_ids.add(baseline_skill_ids[0])
            if len(selected_skill_ids) >= 2 and len(baseline_skill_ids) >= 2 and selected_skill_ids[1] != baseline_skill_ids[1]:
                replaced_skill_ids.add(baseline_skill_ids[1])
        retrieved_skill_ids = {skill["node_id"] for skill in retrieved.get("skills", [])}
        merged = []
        seen = set()
        for skill_id in selected_skill_ids[:2]:
            if skill_id in seen or skill_id not in retrieved_skill_ids:
                continue
            item = dict(plan_by_skill.get(skill_id, {"type": "skill", "id": skill_id, "reason": "llm_selected"}))
            item["reason"] = "llm_selected"
            merged.append(item)
            seen.add(skill_id)
        for item in baseline_plan:
            key = (item.get("type"), item.get("id"))
            if item.get("type") == "skill":
                if item["id"] in seen:
                    continue
                if item["id"] in replaced_skill_ids:
                    continue
                seen.add(item["id"])
            else:
                if key in seen:
                    continue
                seen.add(key)
            merged.append(dict(item))
        return merged

    def _llm_select_skills_for_plan(self, task_description: str, current_observation: str, retrieved: Dict) -> tuple[Dict, List[str]]:
        skills = retrieved.get("skills", [])
        if self.max_llm_calls_per_episode <= 0:
            for idx, skill in enumerate(skills):
                skill["selection_priority"] = idx
            return retrieved, []
        if os.environ.get("SKILLGRAPH_WEBSHOP_LLM_RERANK", "0").lower() not in {"1", "true", "yes"}:
            for idx, skill in enumerate(skills):
                skill["selection_priority"] = idx
            return retrieved, []
        if len(skills) <= 1:
            for idx, skill in enumerate(skills):
                skill["selection_priority"] = idx
            return retrieved, []

        current_stage = infer_webshop_page_stage_from_observation(current_observation)
        stage_filtered = [
            skill for skill in skills
            if current_stage == "mixed" or skill.get("page_stage", "mixed") in {current_stage, "mixed"}
        ] or skills
        top_score = float(stage_filtered[0].get("retrieval_score", 0.0)) if stage_filtered else 0.0
        ambiguous_candidates = [
            skill for skill in stage_filtered
            if top_score - float(skill.get("retrieval_score", top_score)) <= 1.0
        ][:4]
        if len(ambiguous_candidates) <= 1:
            for idx, skill in enumerate(skills):
                skill["selection_priority"] = idx
            return retrieved, []
        candidate_lines = []
        for skill in ambiguous_candidates:
            candidate_lines.append(
                "\n".join(
                    [
                        f"- skill_id: {skill['node_id']}",
                        f"  retrieval_rank: {skill.get('retrieval_rank', -1)}",
                        f"  retrieval_score: {skill.get('retrieval_score', 0.0):.2f}",
                        f"  title: {skill.get('title') or skill.get('name', skill['node_id'])}",
                        f"  principle: {skill.get('principle') or skill.get('description', '')}",
                        f"  when_to_apply: {skill.get('when_to_apply', '')}",
                        f"  page_stage: {skill.get('page_stage', 'mixed')}",
                        f"  constraint_tags: {', '.join(skill.get('constraint_tags', [])[:8])}",
                    ]
                )
            )
        prompt = _build_webshop_rerank_prompt(
            task_description=task_description,
            current_stage=current_stage,
            current_observation=current_observation,
            candidate_lines=candidate_lines,
        )
        try:
            response = self.llm.chat([{"role": "user", "content": prompt}], temperature=0.0, max_tokens=120).strip()
        except Exception:
            response = ""

        selected_skill_ids = _extract_selected_skill_ids_from_response(
            response=response,
            ambiguous_candidates=ambiguous_candidates,
            max_ids=None,
        )
        if not selected_skill_ids:
            for idx, skill in enumerate(skills):
                skill["selection_priority"] = idx
            return retrieved, []

        selected_set = set(selected_skill_ids)
        reordered = [skill for skill in skills if skill["node_id"] in selected_set]
        reordered.sort(key=lambda skill: selected_skill_ids.index(skill["node_id"]))
        reordered.extend([skill for skill in skills if skill["node_id"] not in selected_set])
        for idx, skill in enumerate(reordered):
            skill["selection_priority"] = idx
        retrieved["skills"] = reordered
        return retrieved, selected_skill_ids

    def _refresh_skill_plan_if_needed(self, task_description: str, observation: str, plan_state: Dict) -> None:
        current_stage = infer_webshop_page_stage_from_observation(observation)
        refresh_count = int(plan_state.get("skill_refresh_count", 0))
        if plan_state.get("active_stage") == current_stage and plan_state.get("selected_skill_ids"):
            return
        if refresh_count >= 4:
            return
        plan = self.plan(task_description, observation)
        plan_state["plan"] = plan["plan"]
        plan_state["retrieved_skill_ids"] = plan.get("retrieved_skills", [])
        plan_state["retrieved_atomic_ops"] = plan.get("retrieved_atomic_ops", [])
        plan_state["subgraph_node_ids"] = plan.get("subgraph_node_ids", [])
        plan_state["subgraph_edges"] = plan.get("subgraph_edges", [])
        plan_state["selected_skill_ids"] = plan.get("selected_skill_ids", [])
        plan_state["active_stage"] = current_stage
        plan_state["skill_refresh_count"] = refresh_count + 1

    def _skill_edge_atomic_nodes(self, skill_id: str, edge_type: str) -> List[Dict]:
        if not self.use_graph_edges or skill_id not in self.graph:
            return []
        outputs = []
        for _, dst, edge_data in self.graph.out_edges(skill_id, data=True):
            if not edge_has_type(edge_data, edge_type):
                continue
            if self.graph.nodes[dst].get("node_type") != "atomic":
                continue
            outputs.append(self.graph.nodes[dst] | {"node_id": dst})
        if edge_type == "supports":
            for src, _, edge_data in self.graph.in_edges(skill_id, data=True):
                if not edge_has_type(edge_data, edge_type):
                    continue
                if self.graph.nodes[src].get("node_type") != "atomic":
                    continue
                outputs.append(self.graph.nodes[src] | {"node_id": src})
        return outputs

    def _webshop_skill_query_candidates(self, skill_id: str, task_context: Dict[str, str], plan_state: Dict, limit: int = 4) -> List[str]:
        if skill_id not in self.graph.nodes:
            return []
        node = self.graph.nodes[skill_id]
        outputs: List[str] = []
        seen = set(plan_state.get("search_history", []) or [])
        for action_example in node.get("action_examples", [])[:8]:
            if isinstance(action_example, str) and action_example.startswith("search|query="):
                query = action_example.split("search|query=", 1)[1].strip()
                normalized = _instantiate_query_template(query, task_context)
                if normalized and normalized not in seen and normalized not in outputs:
                    outputs.append(normalized)
        for query in list(node.get("query_examples", [])[:6]) + list((node.get("arg_candidates", {}) or {}).get("query", [])[:6]):
            normalized = _instantiate_query_template(query, task_context)
            if normalized and normalized not in seen and normalized not in outputs:
                outputs.append(normalized)
        return outputs[:limit]

    def _webshop_skill_slot_candidates(self, skill_id: str, slot_key: str, task_context: Dict[str, str], limit: int = 6) -> List[str]:
        outputs: List[str] = []
        if skill_id not in self.graph.nodes:
            return outputs
        node = self.graph.nodes[skill_id]
        arg_candidates = node.get("arg_candidates", {}) or {}
        for value in list(arg_candidates.get(slot_key, []) or []) + list(arg_candidates.get("value", []) or []):
            normalized = _instantiate_query_template(value, task_context)
            if normalized and normalized not in outputs:
                outputs.append(normalized)
                if len(outputs) >= limit:
                    return outputs
        return outputs

    def _webshop_edge_click_action(
        self,
        action_type: str,
        skill_id: str,
        task_context: Dict[str, str],
        clickables: List[str],
        plan_state: Dict,
        recent_actions: set,
    ) -> Optional[str]:
        if action_type == "inspect":
            visited = set(plan_state.get("visited_navigation", []) or [])
            for target in self._webshop_skill_slot_candidates(skill_id, "target", task_context):
                matched = self._match_clickable(clickables, target)
                if matched and matched not in visited:
                    action = f"click[{matched}]"
                    if action not in recent_actions:
                        return action
            for target in clickables:
                if target in {"features", "description", "reviews"} and target not in visited:
                    action = f"click[{target}]"
                    if action not in recent_actions:
                        return action
            return None
        if action_type == "navigate":
            preferred = ["back to search", "next >", "< prev"]
            candidates = self._webshop_skill_slot_candidates(skill_id, "target", task_context) + preferred
            for target in candidates:
                matched = self._match_clickable(clickables, target)
                if matched:
                    action = f"click[{matched}]"
                    if action not in recent_actions:
                        return action
            return None
        if action_type in {"select_size", "select_color"}:
            slot_key = "size" if action_type == "select_size" else "color"
            candidates = []
            if task_context.get(slot_key):
                candidates.append(task_context[slot_key])
            candidates.extend(self._webshop_skill_slot_candidates(skill_id, slot_key, task_context))
            selected_options = set(plan_state.get("selected_options", []) or [])
            for target in candidates:
                if any(self._selected_option_matches_target(selected, target) for selected in selected_options):
                    continue
                matched = self._match_clickable(clickables, target)
                if matched:
                    action = f"click[{matched}]"
                    if action not in recent_actions:
                        return action
        return None

    def _should_use_webshop_edge_action(self, plan_state: Dict) -> bool:
        if not self.use_graph_edges:
            return False
        if plan_state.get("step_count", 0) < 3:
            return False
        if plan_state.get("selected_options") or plan_state.get("detail_evidence_text"):
            return True
        if plan_state.get("query_attempt", 0) >= 1:
            return True
        recent_actions = plan_state.get("recent_actions", [])[-4:]
        recent_observations = plan_state.get("recent_observations", [])[-4:]
        return bool(recent_actions) and len(set(recent_actions)) <= 2 and len(recent_observations) >= 2

    def _edge_guided_webshop_action(self, task_context: Dict[str, str], available_actions: Dict, plan_state: Dict) -> Optional[str]:
        if not self._should_use_webshop_edge_action(plan_state):
            return None
        skill_ids = plan_state.get("selected_skill_ids", []) or [item.get("id") for item in plan_state.get("plan", []) if item.get("type") == "skill"]
        clickables = [click.lower() for click in available_actions.get("clickables", [])]
        has_search_bar = available_actions.get("has_search_bar", False)
        recent_actions = set(plan_state.get("recent_actions", [])[-4:])
        buffered_fallbacks = []
        for skill_id in skill_ids[:2]:
            if not skill_id:
                continue
            for edge_type in ["supports", "recovers_with"]:
                for atomic_node in self._skill_edge_atomic_nodes(skill_id, edge_type):
                    action_type = atomic_node.get("action_type")
                    args = atomic_node.get("args", {})
                    if action_type == "search" and has_search_bar:
                        skill_queries = self._webshop_skill_query_candidates(skill_id, task_context, plan_state, limit=2)
                        query_candidates = list(skill_queries)
                        query_candidates.append(args.get("query", "") or "")
                        query_candidates.extend(self._build_search_queries(task_context, task_context.get("query", ""))[:2])
                        search_history = set(plan_state.get("search_history", []) or [])
                        compatibility_threshold = 0.0 if len(search_history) < 2 else -2.5
                        for query in query_candidates:
                            query = _instantiate_query_template(query, task_context).strip()
                            query = self._normalize_search_query(query)
                            if not query or query in search_history:
                                continue
                            if self._search_query_compatibility(task_context, task_context.get("query", ""), query) <= compatibility_threshold:
                                continue
                            action = f"search[{query}]"
                            if action not in recent_actions:
                                return action
                    if action_type == "inspect":
                        action = self._webshop_edge_click_action(action_type, skill_id, task_context, clickables, plan_state, recent_actions)
                        if action:
                            return action
                    if action_type == "buy" and "buy now" in clickables:
                        if self._passes_buy_gate(task_context, " ".join(plan_state.get("recent_observations", [])[-2:]), plan_state):
                            return self.BUY_ACTION
                    if action_type == "navigate":
                        action = self._webshop_edge_click_action(action_type, skill_id, task_context, clickables, plan_state, recent_actions)
                        if action:
                            if action == self.BACK_ACTION:
                                buffered_fallbacks.append(action)
                            else:
                                return action
                    if action_type in {"select_size", "select_color"}:
                        action = self._webshop_edge_click_action(action_type, skill_id, task_context, clickables, plan_state, recent_actions)
                        if action:
                            return action
        return buffered_fallbacks[0] if buffered_fallbacks else None

    def _graph_stage_action(
        self,
        task_description: str,
        task_context: Dict[str, str],
        observation: str,
        available_actions: Dict,
        plan_state: Dict,
    ) -> Optional[Dict]:
        edge_action = self._edge_guided_webshop_action(task_context, available_actions, plan_state)
        if not edge_action:
            return None
        decision_type = "graph_edge"
        if edge_action.startswith("search["):
            decision_type = "graph_search"
        elif _is_webshop_product_click(edge_action):
            decision_type = "graph_click_product"
        elif edge_action == self.BUY_ACTION:
            decision_type = "graph_detail_buy"
        clickables = [click.lower() for click in available_actions.get("clickables", [])]
        stage = "search" if available_actions.get("has_search_bar", False) else infer_webshop_page_stage_from_observation(observation)
        selected_action = self._select_webshop_candidate(
            task_description=task_description,
            task_context=task_context,
            observation=observation,
            candidates=[edge_action],
            plan_state=plan_state,
            stage=stage,
            clickables=clickables,
        )
        if not selected_action:
            return None
        return {"action": selected_action, "decision_type": decision_type, "candidate": None}

    def _preferred_initial_search_query(self, task_description: str, task_context: Dict, plan_state: Dict) -> str:
        query = plan_state.get("llm_initial_query", "")
        if query:
            return query
        semantic_plan = plan_state.get("semantic_plan", {})
        catalog_queries = self._catalog_query_candidates(task_context, task_description, limit=4)
        if catalog_queries:
            return catalog_queries[0]
        if not plan_state.get("search_history"):
            if not self._should_prefer_llm_query(task_context, semantic_plan):
                return ""
            catalog_choice = self._llm_catalog_query_choice(task_description, task_context=task_context, plan_state=plan_state)
            if catalog_choice:
                plan_state["llm_initial_query"] = catalog_choice
                return catalog_choice
            for query in self._llm_search_queries(task_description, task_context=task_context, plan_state=plan_state):
                if query and self._search_query_compatibility(task_context, task_description, query) > 0.12:
                    plan_state["llm_initial_query"] = query
                    return query
            return ""
        if plan_state.get("llm_calls", 0) >= self.max_llm_calls_per_episode:
            return ""
        catalog_choice = self._llm_catalog_query_choice(task_description, task_context=task_context, plan_state=plan_state)
        if catalog_choice:
            plan_state["llm_initial_query"] = catalog_choice
            return catalog_choice
        for query in self._llm_search_queries(task_description, task_context=task_context, plan_state=plan_state):
            if query and self._search_query_compatibility(task_context, task_description, query) > 0.12:
                plan_state["llm_initial_query"] = query
                return query
        return ""

    @staticmethod
    def _should_prefer_llm_query(task_context: Dict[str, str], semantic_plan: Optional[Dict] = None) -> bool:
        semantic_plan = semantic_plan or {}
        structured_constraints = len(task_context.get("required_terms", []) or [])
        structured_constraints += len(task_context.get("attribute_constraints", {}) or {})
        structured_constraints += int(bool(task_context.get("price_upper")))
        structured_constraints += int(bool(task_context.get("size")))
        structured_constraints += int(bool(task_context.get("color")))
        semantic_constraints = len(semantic_plan.get("must_have_terms", []) or [])
        semantic_constraints += len(semantic_plan.get("avoid_terms", []) or [])
        semantic_constraints += int(bool(semantic_plan.get("core_product")))
        return (structured_constraints + semantic_constraints) >= 3 or task_context.get("task_type", "") == "other"

    @staticmethod
    def _prepare_catalog_entries(catalog_entries: List[Dict[str, str]]) -> List[Dict[str, str]]:
        prepared = []
        for entry in catalog_entries:
            title = str(entry.get("title", "")).strip()
            if not title:
                continue
            title_norm = canonicalize_action_string(title)
            query_norm = canonicalize_action_string(str(entry.get("query", "")))
            category_norm = canonicalize_action_string(
                " ".join(
                    part
                    for part in [
                        str(entry.get("category", "")),
                        str(entry.get("product_category", "")),
                    ]
                    if part
                )
            )
            attributes_norm = [
                canonicalize_action_string(str(attribute))
                for attribute in (entry.get("attributes") or [])
                if canonicalize_action_string(str(attribute))
            ]
            instruction_attributes_norm = [
                canonicalize_action_string(str(attribute))
                for attribute in (entry.get("instruction_attributes") or [])
                if canonicalize_action_string(str(attribute))
            ]
            attributes_text = " ".join(attributes_norm + instruction_attributes_norm)
            token_set = set(title_norm.split()) | set(query_norm.split()) | set(category_norm.split()) | set(attributes_text.split())
            title_tokens = title_norm.split()
            option_values = _catalog_option_values(entry.get("customization_options") or {})
            prepared.append(
                {
                    "asin": str(entry.get("asin", "")).lower(),
                    "title": title,
                    "title_norm": title_norm,
                    "query": str(entry.get("query", "")),
                    "query_norm": query_norm,
                    "category_norm": category_norm,
                    "attributes_norm": attributes_norm,
                    "instruction_attributes_norm": instruction_attributes_norm,
                    "attributes_text": attributes_text,
                    "token_set": token_set,
                    "title_tokens": title_tokens,
                    "size_options": option_values["size"],
                    "color_options": option_values["color"],
                    "option_values_by_key": option_values["all"],
                    "task_type": infer_webshop_task_type(title),
                    "price_min": WebshopSkillGraphAgent._parse_price_range(str(entry.get("price_text", "")))[0],
                }
            )
        return prepared

    def _catalog_dense_title_scores(self, query_text: str) -> Dict[str, float]:
        if os.environ.get("SKILLGRAPH_WEBSHOP_CATALOG_DENSE", "0").lower() not in {"1", "true", "yes"}:
            return {}
        if self.max_llm_calls_per_episode <= 0:
            return {}
        if not query_text or not self.catalog_entries or not hasattr(self.llm, "has_embeddings") or not self.llm.has_embeddings():
            return {}
        cache = getattr(self, "_catalog_embedding_cache", {})
        if not cache:
            title_vectors = self.llm.embed_texts([entry["title_norm"] for entry in self.catalog_entries])
            cache = {entry["asin"]: vector for entry, vector in zip(self.catalog_entries, title_vectors)}
            self._catalog_embedding_cache = cache
        if not hasattr(self, "_catalog_query_embedding_cache"):
            self._catalog_query_embedding_cache = {}
        if query_text not in self._catalog_query_embedding_cache:
            self._catalog_query_embedding_cache[query_text] = self.llm.embed_texts([query_text])[0]
        query_vector = self._catalog_query_embedding_cache.get(query_text, [])
        if not query_vector:
            return {}

        def _cosine(left: List[float], right: List[float]) -> float:
            if not left or not right or len(left) != len(right):
                return 0.0
            dot = 0.0
            left_norm = 0.0
            right_norm = 0.0
            for left_value, right_value in zip(left, right):
                dot += left_value * right_value
                left_norm += left_value * left_value
                right_norm += right_value * right_value
            if left_norm <= 0.0 or right_norm <= 0.0:
                return 0.0
            return dot / math.sqrt(left_norm * right_norm)

        return {
            entry["asin"]: _cosine(query_vector, cache.get(entry["asin"], []))
            for entry in self.catalog_entries
            if entry.get("asin")
        }

    @staticmethod
    def _catalog_option_support(option_values: List[str], target: str) -> float:
        target_norm = _normalize_webshop_option(target)
        if not target_norm:
            return 0.0
        best = 0.0
        for option in option_values:
            option_norm = _normalize_webshop_option(option)
            if not option_norm:
                continue
            if _webshop_option_exact_match(option_norm, target_norm):
                return 1.0
            target_stem = _variant_alpha_stem(target_norm)
            option_stem = _variant_alpha_stem(option_norm)
            if target_stem and option_stem and target_stem == option_stem:
                best = max(best, 0.25)
        return best

    def _catalog_entry_variant_support(self, entry: Dict[str, str], task_context: Dict[str, str]) -> Dict[str, float]:
        size_support = 0.0
        color_support = 0.0
        attribute_support = 0.0
        attribute_exact = 0.0
        if task_context.get("size"):
            size_support = self._catalog_option_support(entry.get("size_options", []), task_context["size"])
        if task_context.get("color"):
            color_support = self._catalog_option_support(entry.get("color_options", []), task_context["color"])
        option_values_by_key = entry.get("option_values_by_key", {}) or {}
        attribute_targets = [
            (key, value)
            for key, value in (task_context.get("attribute_constraints", {}) or {}).items()
            if key not in {"size", "color"} and value
        ]
        if attribute_targets:
            supports = []
            exacts = []
            for key, value in attribute_targets:
                candidates = option_values_by_key.get(canonicalize_action_string(key), [])
                support = self._catalog_option_support(candidates, str(value))
                supports.append(support)
                exacts.append(1.0 if support >= 1.0 else 0.0)
            attribute_support = sum(supports) / max(1, len(supports))
            attribute_exact = sum(exacts) / max(1, len(exacts))
        return {
            "size_support": size_support,
            "color_support": color_support,
            "attribute_support": attribute_support,
            "size_exact": 1.0 if size_support >= 1.0 else 0.0,
            "color_exact": 1.0 if color_support >= 1.0 else 0.0,
            "attribute_exact": attribute_exact,
        }

    def _catalog_entry_task_evidence(
        self,
        entry: Dict[str, str],
        task_context: Dict[str, str],
        task_description: str,
        semantic_plan: Optional[Dict] = None,
    ) -> Dict[str, float]:
        semantic_plan = semantic_plan or {}
        entry_doc = " ".join(
            part
            for part in (entry.get("title_norm", ""), entry.get("query_norm", ""), entry.get("category_norm", ""), entry.get("attributes_text", ""))
            if part
        )
        task_doc = canonicalize_action_string(
            " ".join(
                part
                for part in (
                    task_context.get("query", ""),
                    task_context.get("product_phrase", ""),
                    " ".join(task_context.get("required_terms", [])[:8]),
                    " ".join(str(value) for value in (task_context.get("attribute_constraints", {}) or {}).values()),
                    task_description,
                )
                if part
            )
        )
        stopwords = self._phrase_stopwords()
        required_terms = [
            canonicalize_action_string(term)
            for term in (
                list(task_context.get("required_terms", []) or [])
                + list(semantic_plan.get("must_have_terms", []) or [])
                + list(semantic_plan.get("soft_terms", []) or [])
            )
            if canonicalize_action_string(term)
        ]
        entry_tokens = set(entry_doc.split())
        required_hits = 0.0
        for term in required_terms[:12]:
            term_tokens = [token for token in term.split() if token and token not in stopwords]
            if not term_tokens:
                continue
            overlap = len(set(term_tokens) & entry_tokens) / len(term_tokens)
            required_hits += 1.0 if term in entry_doc else min(1.0, lexical_overlap(term, entry_doc) + 0.25 * overlap)
        attribute_values = [
            canonicalize_action_string(str(value))
            for key, value in (task_context.get("attribute_constraints", {}) or {}).items()
            if key not in {"size", "color"} and canonicalize_action_string(str(value))
        ]
        return {
            "task_overlap": lexical_overlap(task_doc, entry_doc) if task_doc and entry_doc else 0.0,
            "required_hit_rate": required_hits / max(1, len(required_terms[:12])),
            "attribute_hit_rate": sum(1.0 for value in attribute_values if value in entry_doc) / max(1, len(attribute_values)),
        }

    def _catalog_title_hints(self, task_context: Dict[str, str], task_description: str, limit: int = 5) -> List[str]:
        if not self.catalog_entries:
            return []
        budget = self._budget_value(task_context)
        task_type = task_context.get("task_type", "")
        family_tokens = self._product_family_tokens(task_context, task_description)
        query_text = " ".join(
            part for part in [
                canonicalize_action_string(task_context.get("product_phrase", "")),
                canonicalize_action_string(task_context.get("gender", "")),
                canonicalize_action_string(task_context.get("color", "")),
                canonicalize_action_string(" ".join(task_context.get("required_terms", [])[:4])),
                canonicalize_action_string(task_description),
            ] if part
        ).strip()
        dense_scores = self._catalog_dense_title_scores(query_text)
        task_tokens = set(self._webshop_informative_tokens(
            " ".join(
                str(part)
                for part in [
                    task_context.get("product_phrase", ""),
                    task_context.get("gender", ""),
                    task_context.get("color", ""),
                    task_description,
                ]
                if part
            )
        ))
        ranked = []
        for entry in self.catalog_entries:
            variant_support = self._catalog_entry_variant_support(entry, task_context)
            task_evidence = self._catalog_entry_task_evidence(entry, task_context, task_description)
            family_match = len(family_tokens & entry["token_set"]) / max(1, len(family_tokens)) if family_tokens else 1.0
            task_token_match = len(task_tokens & entry["token_set"]) / max(1, len(task_tokens)) if task_tokens else 1.0
            gender = canonicalize_action_string(task_context.get("gender", ""))
            gender_match = 1.0 if not gender else float(gender in entry["token_set"])
            price_match = 1.0 if budget is None else float(entry.get("price_min") is not None and entry["price_min"] <= budget)
            variant_score = self._weighted_mean(
                [
                    (variant_support.get("size_support", 0.0), 1.0 if task_context.get("size") else 0.0),
                    (variant_support.get("color_support", 0.0), 1.0 if task_context.get("color") else 0.0),
                    (variant_support.get("attribute_support", 0.0), 1.0 if task_context.get("attribute_constraints") else 0.0),
                ],
                default=1.0,
            )
            penalties = [
                0.8 * (1.0 - family_match) if family_tokens else 0.0,
                0.5 * (1.0 - gender_match) if gender else 0.0,
                0.4 * (1.0 - price_match) if budget is not None else 0.0,
            ]
            score = self._evidence_score(
                [
                    (float(bool(task_type and entry.get("task_type") == task_type)), 0.5 if task_type else 0.0),
                    (family_match, 1.2),
                    (gender_match, 0.4 if gender else 0.0),
                    (price_match, 0.5 if budget is not None else 0.0),
                    (variant_score, 1.1),
                    (lexical_overlap(query_text, entry["title_norm"]), 0.9),
                    (task_evidence["task_overlap"], 0.8),
                    (task_evidence["required_hit_rate"], 1.0),
                    (task_evidence["attribute_hit_rate"], 0.7),
                    (dense_scores.get(entry["asin"], 0.0), 0.7),
                    (task_token_match, 0.5),
                ],
                scale=4.0,
                penalties=penalties,
            )
            if score > 1.2:
                ranked.append((score, entry["title"]))
        ranked.sort(key=lambda item: item[0], reverse=True)
        hints = []
        for _, title in ranked:
            if title not in hints:
                hints.append(title)
            if len(hints) >= limit:
                break
        return hints

    @staticmethod
    def _remember_result_candidate(plan_state: Dict, action: str, ranked_candidates: List[Dict], catalog_entries_by_asin: Optional[Dict] = None) -> None:
        if not action.startswith("click[") or not action.endswith("]"):
            return
        asin = action[6:-1]
        for candidate in ranked_candidates:
            if candidate.get("asin") == asin:
                plan_state["last_result_candidate_score"] = candidate.get("score", 0.0)
                plan_state["last_result_candidate_title"] = candidate.get("title", "")
                plan_state["last_result_candidate_asin"] = asin
                plan_state["last_result_candidate_core_coverage"] = candidate.get("core_coverage", 1.0)
                if catalog_entries_by_asin is not None:
                    entry = catalog_entries_by_asin.get(asin) or {}
                    plan_state["last_result_candidate_option_values"] = entry.get("option_values_by_key", {}) or {}
                    plan_state["last_result_candidate_catalog_evidence"] = " ".join(
                        part
                        for part in [
                            entry.get("query_norm", ""),
                            entry.get("category_norm", ""),
                            entry.get("attributes_text", ""),
                        ]
                        if part
                    )
                return

    @staticmethod
    def _webshop_simple_action(action: str, decision_type: str) -> Dict:
        return {"action": action, "decision_type": decision_type, "candidate": None}

    @staticmethod
    def _click_action(target: str) -> str:
        return f"click[{target}]"

    @classmethod
    def _available_target_actions(cls, clickables: List[str], targets: Iterable[str]) -> List[str]:
        return [cls._click_action(target) for target in targets if target in clickables]

    @staticmethod
    def _dedupe_actions(actions: List[str]) -> List[str]:
        outputs = []
        for action in actions:
            if action and action not in outputs:
                outputs.append(action)
        return outputs

    def _stage_skill_nodes(self, plan_state: Dict, observation: str) -> List[Tuple[str, Dict]]:
        current_stage = infer_webshop_page_stage_from_observation(observation)
        selected_ids = plan_state.get("selected_skill_ids", []) or []
        plan_items = [item for item in plan_state.get("plan", []) if item.get("type") == "skill"]
        if selected_ids:
            plan_items.sort(key=lambda item: selected_ids.index(item["id"]) if item.get("id") in selected_ids else len(selected_ids))
        outputs = []
        for plan_item in plan_items:
            skill_id = plan_item.get("id")
            if skill_id not in self.graph.nodes:
                continue
            skill = self.graph.nodes[skill_id]
            skill_stage = skill.get("page_stage", "mixed")
            if current_stage != "mixed" and skill_stage not in {current_stage, "mixed"}:
                continue
            outputs.append((skill_id, skill))
        return outputs

    @staticmethod
    def _webshop_click_target(action: str) -> str:
        lowered = (action or "").strip().lower()
        if lowered.startswith("click[") and lowered.endswith("]"):
            return lowered[6:-1]
        return ""

    @classmethod
    def _is_webshop_option_action(cls, action: str) -> bool:
        target = cls._webshop_click_target(action)
        if not target:
            return False
        if target in cls.NON_OPTION_CLICK_TARGETS:
            return False
        return not bool(re.fullmatch(r"b[0-9a-z]{9}", target))

    def _filter_satisfied_option_actions(self, actions: List[str], plan_state: Dict) -> List[str]:
        selected_options = set(plan_state.get("selected_options", []) or [])
        if not selected_options:
            return self._dedupe_actions(actions)
        filtered = []
        for action in self._dedupe_actions(actions):
            if self._is_webshop_option_action(action):
                target = self._webshop_click_target(action)
                if any(self._selected_option_matches_target(selected, target) for selected in selected_options):
                    continue
            filtered.append(action)
        return filtered

    def _webshop_action_payload(
        self,
        action: str,
        observation: str,
        plan_state: Dict,
        ranked_candidates: Optional[List[Dict]] = None,
        default_type: str = "graph_grounded",
    ) -> Dict:
        if ranked_candidates is not None:
            if _is_webshop_product_click(action):
                self._remember_result_candidate(plan_state, action, ranked_candidates, self.catalog_entries_by_asin)
                return self._webshop_simple_action(action, "graph_click_product")
            return self._webshop_simple_action(action, default_type)
        if action.startswith("search["):
            return self._webshop_simple_action(action, "graph_search")
        if action == self.BUY_ACTION:
            return self._webshop_simple_action(action, "graph_detail_buy")
        if action in self.INSPECT_ACTIONS:
            return self._webshop_simple_action(action, "graph_inspect")
        if action in self.NAV_ACTIONS:
            if action == self.BACK_ACTION:
                self._mark_rejected_product(observation, plan_state)
            return self._webshop_simple_action(action, default_type)
        return self._webshop_simple_action(action, "graph_detail_option")

    def _webshop_atomic_nodes_for_action(self, action: str, plan_state: Dict, stage: str = "") -> List[Dict]:
        action_type = self._webshop_action_type(action)
        if not action_type:
            return []
        outputs: List[Dict] = []
        subgraph_ids = set(plan_state.get("subgraph_node_ids", []) or [])
        skill_ids = self._current_stage_skill_ids(plan_state, stage.title() if stage else "")
        skill_ids.extend(item.get("id") for item in plan_state.get("plan", []) if item.get("type") == "skill")
        for skill_id in skill_ids:
            if not skill_id or skill_id not in self.graph.nodes:
                continue
            skill_node = self.graph.nodes[skill_id]
            for op_id in list(skill_node.get("core_ops", []) or []) + list(skill_node.get("support_ops", []) or []):
                if op_id not in self.graph.nodes:
                    continue
                if subgraph_ids and op_id not in subgraph_ids:
                    continue
                node = self.graph.nodes[op_id]
                if node.get("node_type") == "atomic" and node.get("action_type") == action_type:
                    payload = node | {"node_id": op_id, "source_skill": skill_id, "source_skill_node": skill_node}
                    if payload not in outputs:
                        outputs.append(payload)
        if outputs:
            return outputs
        for node_id in plan_state.get("retrieved_atomic_ops", []) or []:
            if node_id in self.graph.nodes:
                node = self.graph.nodes[node_id]
                if node.get("node_type") == "atomic" and node.get("action_type") == action_type:
                    outputs.append(node | {"node_id": node_id})
        return outputs

    @staticmethod
    def _webshop_action_type(action: str) -> str:
        lowered = action.lower().strip()
        if lowered.startswith("search["):
            return "search"
        if _is_webshop_product_click(lowered):
            return "click_product"
        if lowered == WebshopSkillGraphAgent.BUY_ACTION:
            return "buy"
        if lowered in WebshopSkillGraphAgent.INSPECT_ACTIONS:
            return "inspect"
        if lowered in WebshopSkillGraphAgent.NAV_ACTIONS:
            return "navigate"
        if lowered.startswith("click[") and lowered.endswith("]"):
            return "click"
        return ""

    def _webshop_recent_stuck(self, plan_state: Dict) -> bool:
        actions = [str(action).strip().lower() for action in plan_state.get("recent_actions", [])[-4:] if str(action).strip()]
        if not actions:
            return False
        latest_observation = str(plan_state.get("recent_observations", [""])[-1] if plan_state.get("recent_observations") else "").lower()
        if any(marker in latest_observation for marker in ["nothing happens", "invalid", "there is no", "no known action"]):
            return True
        if len(actions) >= 3 and len(set(actions[-3:])) == 1:
            return True
        if len(actions) >= 4 and len(set(actions[-4:])) <= 2:
            return True
        return False

    def _webshop_grounded_candidates(
        self,
        actions: List[str],
        task_context: Dict[str, str],
        task_description: str,
        observation: str,
        plan_state: Dict,
        stage: str,
        ranked_candidates: Optional[List[Dict]] = None,
        clickables: Optional[List[str]] = None,
    ) -> List[Dict]:
        del task_context, task_description, clickables
        outputs: List[Dict] = []
        recent_stuck = self._webshop_recent_stuck(plan_state)
        for action in self._dedupe_actions(actions):
            action_type = self._webshop_action_type(action)
            atomic_nodes = self._webshop_atomic_nodes_for_action(action, plan_state, stage=stage)
            if not atomic_nodes:
                mode = "fallback"
                reason = "valid page action not directly tied to a retrieved atomic node"
                node_payloads = [{}]
            else:
                mode = "continue_skill"
                reason = "candidate action grounded by retrieved HiSkill atomic op"
                node_payloads = atomic_nodes[:2]
            if action_type == "buy":
                mode = "continue_skill" if atomic_nodes else "execute_atomic"
            elif action_type in {"click", "navigate", "inspect"} and atomic_nodes:
                mode = "insert_support" if action_type in {"navigate", "inspect"} else "continue_skill"
            if recent_stuck:
                recovery_nodes = []
                for node in atomic_nodes:
                    recovery_nodes.extend(self._grounded_subgraph_neighbors(plan_state, node.get("node_id", ""), "recovers_with", direction="out"))
                    if node.get("source_skill"):
                        recovery_nodes.extend(self._grounded_subgraph_neighbors(plan_state, node["source_skill"], "recovers_with", direction="out"))
                if recovery_nodes:
                    mode = "switch_recovery"
                    reason = "recent actions look stuck; recovers_with edge is available"
            product_evidence = ""
            if _is_webshop_product_click(action):
                asin = action.lower()[6:-1]
                for candidate in ranked_candidates or []:
                    if candidate.get("asin") == asin:
                        product_evidence = f"title={candidate.get('title', '')}; price={candidate.get('price_text', '')}; score={candidate.get('score', 0.0):.2f}"
                        break
            for node in node_payloads:
                outputs.append(
                    {
                        "action": action,
                        "mode": mode,
                        "reason": "; ".join(part for part in [reason, product_evidence] if part),
                        "node_id": node.get("node_id", ""),
                        "source_skill": node.get("source_skill", ""),
                        "edge_type": "recovers_with" if mode == "switch_recovery" else ("supports" if mode == "insert_support" else "decomposes_to"),
                    }
                )
        return outputs

    def _webshop_should_use_grounded_llm(
        self,
        stage: str,
        actions: List[str],
        plan_state: Dict,
        ranked_candidates: Optional[List[Dict]] = None,
    ) -> bool:
        if plan_state.get("llm_calls", 0) >= self.max_llm_calls_per_episode:
            return False
        if int(plan_state.get("grounded_llm_calls", 0) or 0) >= self.max_grounded_llm_calls_per_episode:
            return False
        if self._webshop_recent_stuck(plan_state):
            return True
        if len(actions) <= 1:
            return False
        unique_action_types = {self._webshop_action_type(action) for action in actions}
        if len(unique_action_types) > 1 and plan_state.get("step_count", 0) > 2 and plan_state.get("query_attempt", 0) >= 1:
            return True
        if stage == "search":
            query_actions = [action for action in actions if action.startswith("search[")]
            if len(query_actions) > 1 and (
                plan_state.get("pending_search_rewrite")
                or plan_state.get("query_attempt", 0) >= 1
            ):
                return True
        if stage == "result" and ranked_candidates and len(ranked_candidates) > 1:
            top = float(ranked_candidates[0].get("score", 0.0) or 0.0)
            second = float(ranked_candidates[1].get("score", 0.0) or 0.0)
            if top < 1.2 or abs(top - second) < max(0.20, 0.15 * max(abs(top), 1.0)):
                return True
        if stage == "detail":
            if self.BUY_ACTION in actions and (
                plan_state.get("last_result_candidate_core_coverage", 1.0) < 0.70
                or (len(actions) > 2 and plan_state.get("query_attempt", 0) >= 1)
            ):
                return True
        return False

    def _select_webshop_candidate(
        self,
        task_description: str,
        task_context: Dict[str, str],
        observation: str,
        candidates: List[str],
        plan_state: Dict,
        stage: str,
        ranked_candidates: Optional[List[Dict]] = None,
        use_llm_when_ambiguous: bool = True,
        clickables: Optional[List[str]] = None,
    ) -> Optional[str]:
        candidates = self._filter_satisfied_option_actions(candidates, plan_state)
        if not candidates:
            return None
        grounded_candidates = self._webshop_grounded_candidates(
            actions=candidates,
            task_context=task_context,
            task_description=task_description,
            observation=observation,
            plan_state=plan_state,
            stage=stage,
            ranked_candidates=ranked_candidates,
            clickables=clickables,
        )
        if grounded_candidates:
            use_grounded_llm = use_llm_when_ambiguous and self._webshop_should_use_grounded_llm(
                stage,
                candidates,
                plan_state,
                ranked_candidates=ranked_candidates,
            )
            if use_grounded_llm:
                previous_policy = getattr(self, "grounded_llm_policy", "auto")
                self.grounded_llm_policy = "llm"
                try:
                    decision = self._grounded_llm_decision(
                        env_name="webshop",
                        task_description=task_description,
                        observation=observation,
                        ledger=plan_state,
                        candidates=grounded_candidates,
                        valid_actions=candidates,
                        fallback_action=candidates[0],
                        extra_context=(
                            f"WebShop page stage: {stage}\n"
                            f"Constraints: {self._format_constraints(task_context)}\n"
                            f"{self._result_candidate_evidence(task_context, task_description, observation, set(plan_state.get('visited_products', [])))}\n"
                            f"Selected options: {sorted(plan_state.get('selected_options', []))}\n"
                            f"Visited navigation: {plan_state.get('visited_navigation', [])[-4:]}\n"
                        ),
                    )
                finally:
                    self.grounded_llm_policy = previous_policy
                if decision and decision.get("action") in candidates:
                    plan_state["last_grounded_decision"] = {
                        "stage": stage,
                        "decision_type": decision.get("decision_type", ""),
                        "grounded_mode": decision.get("grounded_mode", ""),
                        "grounded_llm_used": bool(decision.get("grounded_llm_used", False)),
                    }
                    if stage == "search" and decision.get("grounded_llm_used", False):
                        plan_state["grounded_search_llm_used"] = True
                    return decision["action"]
            direct_decision = self._grounded_direct_decision(
                self._grounded_candidate_items(grounded_candidates),
                valid_actions=candidates,
                ledger=plan_state,
            )
            if direct_decision and direct_decision.get("action") in candidates:
                plan_state["last_grounded_decision"] = {
                    "stage": stage,
                    "decision_type": direct_decision.get("decision_type", ""),
                    "grounded_mode": direct_decision.get("grounded_mode", ""),
                    "grounded_llm_used": bool(direct_decision.get("grounded_llm_used", False)),
                }
                return direct_decision["action"]
        return candidates[0]

    def _webshop_missing_required_variants(
        self,
        task_context: Dict[str, str],
        clickables: List[str],
        selected_options: set[str],
    ) -> List[str]:
        return [
            _normalize_webshop_option(target)
            for _, target in self._unsatisfied_required_targets(task_context, clickables, selected_options)
            if _normalize_webshop_option(target)
        ]

    def _webshop_required_variant_actions(
        self,
        task_context: Dict[str, str],
        clickables: List[str],
        selected_options: set[str],
    ) -> List[str]:
        actions = []
        for _, target in self._unsatisfied_required_targets(task_context, clickables, selected_options):
            matched = self._match_clickable_exact(clickables, target)
            if matched:
                action = f"click[{matched}]"
                if action not in actions:
                    actions.append(action)
        return actions

    def _webshop_prepare_detail_candidates(
        self,
        detail_candidates: List[str],
        clickables: List[str],
        allow_buy_path: bool,
        force_back: bool,
    ) -> List[str]:
        prepared = list(detail_candidates)
        if allow_buy_path:
            allowed_detail_actions = {
                self.BUY_ACTION,
                *self.INSPECT_ACTIONS,
                self.BACK_ACTION,
                self._click_action(self.PREV_TARGET),
                self._click_action(self.NEXT_TARGET),
            }
            prepared = [action for action in prepared if action in allowed_detail_actions]
        if force_back and self.BACK_TARGET in clickables and self.BACK_ACTION not in prepared:
            prepared.insert(0, self.BACK_ACTION)
        return prepared

    def _webshop_result_followup_action(
        self,
        total_results: int,
        page_info: Dict[str, int],
        clickables: List[str],
        query_attempt: int,
        query_count: int,
    ) -> List[str]:
        actions = []
        if total_results <= 0:
            return actions
        if page_info["total"] > 10 and page_info["page"] > 0:
            max_page = (page_info["total"] + 9) // 10
            if page_info["page"] < max_page and self.NEXT_TARGET in clickables:
                actions.append(self._click_action(self.NEXT_TARGET))
        if self.BACK_TARGET in clickables and query_attempt < query_count - 1:
            actions.append(self.BACK_ACTION)
        if page_info["total"] > 0 and page_info["page"] > 0:
            max_page = (page_info["total"] + 9) // 10
            if page_info["page"] >= max_page and self.BACK_TARGET in clickables and query_attempt < query_count - 1:
                actions.append(self.BACK_ACTION)
        return self._dedupe_actions(actions)

    def _fallback_navigation_candidates(
        self,
        clickables: List[str],
        page_info: Dict[str, int],
        plan_state: Dict,
    ) -> List[str]:
        visited_navigation = set(plan_state.get("visited_navigation", []))
        actions = []
        for target in self.INSPECT_TARGETS:
            if target in clickables and target not in visited_navigation:
                actions.append(self._click_action(target))
                break
        if self.PREV_TARGET in clickables and self.BUY_TARGET not in clickables:
            actions.append(self._click_action(self.PREV_TARGET))
        if self.NEXT_TARGET in clickables and page_info["total"] > 10 and page_info["page"] > 0:
            max_page = (page_info["total"] + 9) // 10
            if page_info["page"] < max_page:
                actions.append(self._click_action(self.NEXT_TARGET))
        if self.NEXT_TARGET in clickables and self.BACK_TARGET not in clickables:
            actions.append(self._click_action(self.NEXT_TARGET))
        if self.BACK_TARGET in clickables:
            actions.append(self.BACK_ACTION)
        return self._dedupe_actions(actions)


    def _build_webshop_detail_assessment_prompt(
        self,
        task_description: str,
        task_context: Dict[str, str],
        selected_options: List[str],
        title: str,
        combined_evidence: str,
    ) -> str:
        return (
            "Assess whether the current WebShop detail page satisfies the shopping instruction.\n"
            "Return JSON only with keys:\n"
            "{"
            "\"product_match\": true/false, "
            "\"constraints_satisfied\": [strings], "
            "\"constraints_violated\": [strings], "
            "\"constraints_unknown\": [strings], "
            "\"variant_ready\": true/false, "
            "\"recommendation\": \"buy\" | \"back\" | \"inspect\""
            "}\n"
            "Rules:\n"
            "- Unknown is not the same as violated.\n"
            "- product_match should be false only if the item is clearly the wrong product/category.\n"
            "- variant_ready is true only when required size/color selections appear satisfied.\n"
            "- recommend buy only when product_match is true, no hard violation is evident, and variant_ready is true.\n\n"
            f"Task: {task_description}\n"
            f"Hard constraints: {self._format_constraints(task_context)}\n"
            f"Selected options: {selected_options}\n"
            f"Title: {title}\n"
            f"Evidence: {combined_evidence[:2400]}\n"
        )
    def _build_webshop_catalog_query_choice_prompt(
        self,
        task_description: str,
        task_context: Dict[str, str],
        catalog_hints: List[str],
    ) -> str:
        return (
            "Choose the best title-based ecommerce search query from the candidate catalog titles.\n"
            "Use only one candidate title as the basis of the query.\n"
            "You may copy the full title exactly, or shorten it slightly, but do not invent a different product family.\n"
            "Do not switch gender unless the instruction itself requires it.\n"
            "Return only the query, or NONE if none of the titles are plausible.\n\n"
            f"Instruction: {task_description}\n"
            f"Hard constraints: {self._format_constraints(task_context)}\n"
            f"Core product phrase: {task_context.get('product_phrase', '')}\n"
            "Candidate titles:\n"
            + "\n".join(f"- {title}" for title in catalog_hints)
        )

    def _build_webshop_search_queries_prompt(
        self,
        task_description: str,
        task_context: Dict[str, str],
        plan_state: Dict,
        catalog_hints: List[str],
        semantic_plan: Dict,
    ) -> str:
        history = plan_state.get("search_history", [])
        rejected_titles = plan_state.get("rejected_titles", [])
        return (
            "Generate 4 short ecommerce search queries for this shopping instruction.\n"
            "Order them from highest recall to more constrained.\n"
            "Query 1 should be broad and likely to return results.\n"
            "Later queries may add one discriminative constraint, but avoid exact size, price, rare color codes, laundry instructions, and niche labels unless essential.\n"
            "Do not switch to a different gender or unrelated product family.\n"
            "Use the semantic plan if provided.\n"
            "Do not repeat failed queries.\n"
            "No explanations. Return one query per line.\n\n"
            f"Instruction: {task_description}\n"
            f"Hard constraints: {self._format_constraints(task_context)}\n"
            f"Core product phrase: {task_context.get('product_phrase', '')}\n"
            f"Semantic plan: {json.dumps(semantic_plan, ensure_ascii=False)}\n"
            f"Search guidance:\n{self._format_stage_skill_guidance(plan_state, 'search')}\n"
            f"Failed queries so far: {history[-4:]}\n"
            f"Rejected product titles: {rejected_titles[-4:]}\n"
            f"Catalog title hints: {catalog_hints}\n"
        )

    def _build_webshop_semantic_plan_prompt(
        self,
        task_description: str,
        task_context: Dict[str, str],
    ) -> str:
        return (
            "Extract a concise shopping plan for a WebShop instruction.\n"
            "Return JSON only with keys:\n"
            "{"
            "\"core_product\": string, "
            "\"product_aliases\": [strings], "
            "\"must_have_terms\": [strings], "
            "\"soft_terms\": [strings], "
            "\"avoid_terms\": [strings], "
            "\"variant_constraints\": {\"size\": string, \"color\": string}, "
            "\"buy_requirements\": [strings]"
            "}\n"
            "Rules:\n"
            "- core_product should be a short marketplace-style noun phrase.\n"
            "- product_aliases may contain close alternative surface forms, but not unrelated categories.\n"
            "- must_have_terms are non-variant hard semantic constraints.\n"
            "- soft_terms are helpful but optional search hints.\n"
            "- avoid_terms are strong mismatch indicators.\n"
            "- Do not include price in must_have_terms.\n"
            "- Keep each list short.\n\n"
            f"Instruction: {task_description}\n"
            f"Parsed constraints: {self._format_constraints(task_context)}\n"
        )

    def _format_graph_guidance(self, plan_state: Dict, observation: str = "") -> str:
        lines = []
        for skill_id, skill in self._stage_skill_nodes(plan_state, observation):
            title = skill.get("title") or skill.get("name", skill_id)
            principle = skill.get("principle") or skill.get("description", "")
            when_to_apply = skill.get("when_to_apply", "")
            tags = skill.get("constraint_tags", [])
            lines.append(f"- {title}: {principle}")
            if when_to_apply:
                lines.append(f"  When: {when_to_apply}")
            if tags:
                lines.append(f"  Tags: {', '.join(tags[:6])}")
            prestates = skill.get("prestates", [])[:4]
            poststates = skill.get("poststates", [])[:4]
            if prestates:
                lines.append(f"  PreStates: {' | '.join(prestates)}")
            if poststates:
                lines.append(f"  PostStates: {' | '.join(poststates)}")
            query_examples = skill.get("query_examples", [])[:2]
            if query_examples:
                lines.append(f"  Query examples: {' | '.join(query_examples)}")
            action_examples = skill.get("action_examples", [])[:3]
            if action_examples:
                lines.append(f"  Actions: {' | '.join(action_examples)}")
            failure_modes = skill.get('failure_modes', [])[:2]
            if failure_modes:
                lines.append(f"  Avoid: {' | '.join(failure_modes)}")
        if not lines:
            return "No explicit skill guidance."
        return "\n".join(lines)

    def _current_stage_skill_ids(self, plan_state: Dict, observation: str) -> List[str]:
        return [skill_id for skill_id, _ in self._stage_skill_nodes(plan_state, observation)]

    def _current_stage_action_types(self, plan_state: Dict, observation: str) -> set[str]:
        outputs = set()
        for skill_id in self._current_stage_skill_ids(plan_state, observation):
            skill = self.graph.nodes[skill_id]
            for op_id in skill.get("core_ops", []):
                if op_id in self.graph.nodes:
                    outputs.add(self.graph.nodes[op_id].get("action_type", ""))
        return outputs

    def _current_stage_skills(self, plan_state: Dict, observation: str) -> List[Dict]:
        return [skill for _, skill in self._stage_skill_nodes(plan_state, observation)]

    def _format_webshop_skill_guidance(self, plan_state: Dict) -> str:
        graph_guidance = self._format_graph_guidance(plan_state)
        return graph_guidance if graph_guidance != "No explicit skill guidance." else "Follow retrieved WebShop skills."

    def _format_stage_skill_guidance(self, plan_state: Dict, stage: str) -> str:
        observation_stub = ""
        if stage == "search":
            observation_stub = "Search"
        elif stage == "result":
            observation_stub = "Page 1 (Total results: 10)"
        elif stage == "detail":
            observation_stub = "Price: $10.00 [SEP] Buy Now"
        graph_guidance = self._format_graph_guidance(plan_state, observation_stub)
        if graph_guidance != "No explicit skill guidance.":
            return graph_guidance
        return self._format_webshop_skill_guidance(plan_state)

    @staticmethod
    def _query_gender_conflict(task_context: Dict[str, str], query: str) -> bool:
        gender = canonicalize_action_string(task_context.get("gender", ""))
        if not gender:
            return False
        normalized = canonicalize_action_string(query)
        normalized = re.sub(r"\bmens\b", "men", normalized)
        normalized = re.sub(r"\bwomens\b", "women", normalized)
        opposite = {
            "men": {"women", "womens", "girls"},
            "women": {"men", "mens", "boys"},
            "boys": {"women", "womens", "girls"},
            "girls": {"men", "mens", "boys"},
        }.get(gender, set())
        return any(token in normalized.split() for token in opposite)

    def _product_family_tokens(self, task_context: Dict[str, str], task_description: str) -> set[str]:
        outputs = set()
        stopwords = self._phrase_stopwords()
        for term in self._extract_product_terms(task_context, task_description):
            for token in canonicalize_action_string(term).split():
                if len(token) <= 2 or token in stopwords:
                    continue
                outputs.add(token)
        return outputs

    def _gender_anchored_product_phrase(self, task_context: Dict[str, str], task_description: str) -> str:
        """Extract the noun phrase immediately after the demographic anchor in the instruction."""
        gender = canonicalize_action_string(task_context.get("gender", "") or self._extract_gender(task_description))
        if not gender:
            return ""
        normalized = canonicalize_action_string(task_context.get("query", "") or task_description)
        tokens = normalized.split()
        if gender not in tokens:
            return ""
        blocked = set()
        for value in [
            task_context.get("size", ""),
            task_context.get("color", ""),
            task_context.get("price_upper", ""),
            *list((task_context.get("attribute_constraints", {}) or {}).values()),
        ]:
            blocked.update(canonicalize_action_string(str(value)).split())
        phrase_tokens: List[str] = []
        for token in tokens[tokens.index(gender) + 1:]:
            if token in {"with", "for"}:
                break
            if token in {"and", "or"} or token in blocked or re.fullmatch(r"\d+(?:\.\d+)?", token):
                continue
            phrase_tokens.append(token)
            if len(phrase_tokens) >= 5:
                break
        if not phrase_tokens:
            return ""
        return " ".join([gender, *phrase_tokens])

    def _product_core_token_weights(
        self,
        task_context: Dict[str, str],
        task_description: str,
        semantic_plan: Optional[Dict] = None,
    ) -> Dict[str, float]:
        core_query = canonicalize_action_string(
            (semantic_plan or {}).get("core_product", "")
            or self._extract_core_product_query(task_context, task_description)
        )
        stopwords = self._phrase_stopwords() | {"men", "women", "girls", "boys"}
        weights: Dict[str, float] = {}
        for token in core_query.split():
            if len(token) <= 2 or token in stopwords or re.fullmatch(r"\d+(?:\.\d+)?", token):
                continue
            stem = _light_token_stem(token)
            if not stem:
                continue
            weights[stem] = max(weights.get(stem, 0.0), self._catalog_token_specificity(token))
        return weights

    @staticmethod
    def _core_coverage_from_text(core_weights: Dict[str, float], text: str) -> float:
        if not core_weights:
            return 1.0
        text_stems = {
            _light_token_stem(token)
            for token in canonicalize_action_string(text).split()
            if token
        }
        total_weight = sum(core_weights.values()) or 1.0
        matched_weight = sum(weight for stem, weight in core_weights.items() if stem in text_stems)
        return matched_weight / total_weight

    @staticmethod
    def _missing_strong_core_tokens(core_weights: Dict[str, float], text: str) -> int:
        if not core_weights:
            return 0
        text_stems = {
            _light_token_stem(token)
            for token in canonicalize_action_string(text).split()
            if token
        }
        mean_weight = sum(core_weights.values()) / max(1, len(core_weights))
        strong_cutoff = max(3.8, mean_weight)
        return sum(
            1
            for stem, weight in core_weights.items()
            if weight >= strong_cutoff and stem not in text_stems
        )

    def _query_family_match_score(self, task_context: Dict[str, str], task_description: str, query: str) -> float:
        resolved_phrase = canonicalize_action_string(self._extract_core_product_query(task_context, task_description))
        resolved_phrase = " ".join(
            token for token in resolved_phrase.split()
            if token not in {"men", "women", "girls", "boys"}
        )
        return self._phrase_alignment_score(resolved_phrase, query, blocked={"men", "women", "girls", "boys"})

    @staticmethod
    def _query_recall_penalty(query: str) -> float:
        normalized = canonicalize_action_string(query)
        tokens = normalized.split()
        if not tokens:
            return 1.0
        length_penalty = max(0.0, (len(tokens) - 8) / 8.0)
        digit_penalty = 0.1 if any(re.search(r"\d", token) for token in tokens) else 0.0
        return min(1.0, 0.6 * length_penalty + digit_penalty)

    def _query_graph_example_support(self, query: str) -> float:
        tokens = [
            token
            for token in canonicalize_action_string(query).split()
            if token and token not in self._phrase_stopwords()
        ]
        if not tokens:
            return 0.0
        supported = sum(1 for token in tokens if self.webshop_query_token_df.get(token, 0) > 0)
        return supported / max(1, len(tokens))

    def _query_family_coverage(self, task_context: Dict[str, str], task_description: str, query: str) -> float:
        family_tokens = self._product_family_tokens(task_context, task_description)
        if not family_tokens:
            return 1.0
        query_tokens = {_light_token_stem(token) for token in canonicalize_action_string(query).split()}
        family_stems = {_light_token_stem(token) for token in family_tokens}
        return len(family_stems & query_tokens) / max(1, len(family_stems))

    def _query_required_evidence_score(self, task_context: Dict[str, str], query: str) -> float:
        query_tokens = set(canonicalize_action_string(query).split())
        if not query_tokens:
            return 0.0
        stopwords = self._phrase_stopwords()
        evidence_groups: List[set[str]] = []
        for value in [task_context.get("color", ""), task_context.get("size", "")]:
            tokens = {
                token
                for token in canonicalize_action_string(value).split()
                if len(token) > 2 and token not in stopwords
            }
            if tokens:
                evidence_groups.append(tokens)
        for term in task_context.get("required_terms", [])[:8]:
            tokens = {
                token
                for token in canonicalize_action_string(term).split()
                if len(token) > 2 and token not in stopwords
            }
            if tokens:
                evidence_groups.append(tokens)
        for key, value in (task_context.get("attribute_constraints", {}) or {}).items():
            if key in {"size", "color"}:
                continue
            if not self._is_search_friendly_term(str(value)):
                continue
            tokens = {
                token
                for token in canonicalize_action_string(str(value)).split()
                if len(token) > 2 and token not in stopwords
            }
            if tokens:
                evidence_groups.append(tokens)
        if not evidence_groups:
            return 1.0
        return sum(len(tokens & query_tokens) / max(1, len(tokens)) for tokens in evidence_groups) / len(evidence_groups)

    def _search_query_compatibility(self, task_context: Dict[str, str], task_description: str, query: str) -> float:
        normalized = canonicalize_action_string(query)
        if not normalized:
            return -1.0
        if self._query_gender_conflict(task_context, normalized):
            return -1.0
        resolved_phrase = self._resolved_product_phrase(task_context, task_description)
        target_text = canonicalize_action_string(
            " ".join(
                part
                for part in [
                    task_context.get("query", ""),
                    resolved_phrase,
                    task_context.get("task_type", "").replace("_", " "),
                    task_description,
                ]
                if part
            )
        )
        core_weights = self._product_core_token_weights(task_context, task_description)
        family_coverage = self._query_family_coverage(task_context, task_description, normalized)
        required_evidence = self._query_required_evidence_score(task_context, normalized)
        graph_support = self._query_graph_example_support(normalized)
        core_coverage = self._core_coverage_from_text(core_weights, normalized)
        gender = canonicalize_action_string(task_context.get("gender", ""))
        gender_match = 1.0 if not gender else float(gender in normalized.split())
        penalties = [
            self._query_recall_penalty(normalized),
            max(0.0, 0.45 - family_coverage),
            max(0.0, 0.35 - core_coverage) if core_weights else 0.0,
        ]
        return self._evidence_score(
            [
                (max(0.0, _similarity(normalized, target_text)), 0.8),
                ((self._query_family_match_score(task_context, task_description, normalized) + 1.0) / 2.0, 1.0),
                (family_coverage, 1.0),
                (required_evidence, 0.8),
                (graph_support, 0.5),
                (core_coverage, 0.8),
                (gender_match, 0.2 if gender else 0.0),
            ],
            scale=2.0,
            penalties=penalties,
        )

    def _catalog_query_candidates(
        self,
        task_context: Dict[str, str],
        task_description: str,
        limit: int = 8,
        strict_family: bool = True,
    ) -> List[str]:
        candidates: List[Tuple[float, str]] = []
        seen = set()
        for title in self._catalog_title_hints(task_context, task_description, limit=max(limit, 5)):
            normalized = canonicalize_action_string(title)
            if not normalized:
                continue
            variants = [normalized]
            tokens = normalized.split()
            if len(tokens) > 6:
                variants.append(" ".join(tokens[:6]))
            if len(tokens) > 8:
                variants.append(" ".join(tokens[:8]))
            for query in variants:
                query = self._normalize_search_query(query)
                if not query or query in seen:
                    continue
                seen.add(query)
                if strict_family and self._query_family_match_score(task_context, task_description, query) < -0.2:
                    continue
                score = self._search_query_compatibility(task_context, task_description, query)
                candidates.append((score, query))
        candidates.sort(key=lambda item: (-item[0], item[1]))
        return [query for score, query in candidates[:limit] if score > -0.2]

    def _catalog_bridge_queries(self, task_context: Dict[str, str], task_description: str, limit: int = 8) -> List[str]:
        gender = canonicalize_action_string(task_context.get("gender", ""))
        candidates: List[str] = []
        seen = set()
        for title in self._catalog_title_hints(task_context, task_description, limit=max(limit, 6)):
            tokens = self._webshop_informative_tokens(title, blocked={gender})
            if not tokens:
                continue
            ranked_tokens = sorted(tokens, key=lambda token: (-self._catalog_token_specificity(token), token))
            query_tokens: List[str] = []
            if gender:
                query_tokens.append(gender)
            for token in ranked_tokens:
                if token not in query_tokens:
                    query_tokens.append(token)
                if len(query_tokens) >= (3 if gender else 2):
                    break
            if not query_tokens:
                continue
            query = self._normalize_search_query(" ".join(query_tokens))
            if not query or query in seen:
                continue
            seen.add(query)
            if self._query_gender_conflict(task_context, query):
                continue
            candidates.append(query)
            if len(candidates) >= limit:
                break
        return candidates[:limit]

    def _graph_query_examples(self, task_context: Dict[str, str], task_description: str, plan_state: Dict) -> List[str]:
        queries: List[str] = []
        source_skills = []
        source_skills.extend(self._current_stage_skills(plan_state, "Search"))
        for plan_item in plan_state.get("plan", []):
            if plan_item.get("type") != "skill":
                continue
            skill_id = plan_item.get("id")
            if skill_id not in self.graph.nodes:
                continue
            node = self.graph.nodes[skill_id]
            if node.get("page_stage") in {"search", "mixed"}:
                source_skills.append(node)
        seen = set()
        for node in source_skills:
            for action_example in node.get("action_examples", [])[:8]:
                if isinstance(action_example, str) and action_example.startswith("search|query="):
                    query = action_example.split("search|query=", 1)[1].strip()
                    normalized = _instantiate_query_template(query, task_context)
                    if normalized and normalized not in seen:
                        seen.add(normalized)
                        queries.append(normalized)
            for query in node.get("query_examples", [])[:6]:
                normalized = _instantiate_query_template(query, task_context)
                if normalized and normalized not in seen:
                    seen.add(normalized)
                    queries.append(normalized)
            for query in (node.get("arg_candidates", {}) or {}).get("query", [])[:6]:
                normalized = _instantiate_query_template(query, task_context)
                if normalized and normalized not in seen:
                    seen.add(normalized)
                    queries.append(normalized)

        if not queries:
            return []

        ranked = []
        for query in queries:
            normalized = self._normalize_search_query(query)
            if not normalized:
                continue
            score = self._evidence_score(
                [
                    ((self._search_query_compatibility(task_context, task_description, normalized) + 1.0) / 2.0, 1.0),
                    (self._query_graph_example_support(normalized), 0.8),
                    (self._query_required_evidence_score(task_context, normalized), 0.8),
                    (self._query_family_coverage(task_context, task_description, normalized), 1.0),
                    (self._query_corpus_evidence(task_context, task_description, normalized), 0.7),
                ],
                scale=2.0,
                penalties=[float(any("constraint" in token for token in normalized.split()))],
            )
            ranked.append((score, query))
        ranked.sort(key=lambda item: (-item[0], item[1]))
        return [query for score, query in ranked[:8] if score > 0.22]

    def _rank_webshop_search_sources(
        self,
        task_context: Dict[str, str],
        task_description: str,
        source_groups: List[Tuple[str, List[str]]],
        tried_queries: set[str],
        limit: int = 6,
    ) -> List[str]:
        candidates: List[Tuple[float, int, str]] = []
        seen = set()
        order = 0
        for source, queries in source_groups:
            for raw_query in queries:
                query = self._normalize_search_query(raw_query)
                if not query or query in seen or query in tried_queries:
                    continue
                if self._query_gender_conflict(task_context, query):
                    continue
                seen.add(query)
                compatibility = self._search_query_compatibility(task_context, task_description, query)
                if compatibility <= -0.95:
                    continue
                family_coverage = self._query_family_coverage(task_context, task_description, query)
                graph_support = self._query_graph_example_support(query)
                corpus_evidence = self._query_corpus_evidence(task_context, task_description, query)
                required_evidence = self._query_required_evidence_score(task_context, query)
                core_weights = self._product_core_token_weights(task_context, task_description)
                core_coverage = self._core_coverage_from_text(core_weights, query)
                missing_strong_core = self._missing_strong_core_tokens(core_weights, query)
                query_tokens = query.split()
                color = canonicalize_action_string(task_context.get("color", ""))
                size = canonicalize_action_string(task_context.get("size", ""))
                has_variant = bool(
                    (color and set(color.split()) <= set(query_tokens))
                    or (size and set(size.split()) <= set(query_tokens))
                )
                searchable_constraints = [value for value in (color, size) if value and self._is_search_friendly_term(value)]
                constraint_coverage = sum(
                    1.0 for value in searchable_constraints if set(value.split()) <= set(query_tokens)
                ) / max(1, len(searchable_constraints)) if searchable_constraints else 1.0
                compactness = min(1.0, 6.0 / max(1.0, float(len(query_tokens))))
                source_support = 1.0 if source == "graph" else (0.65 if source == "catalog" else (0.55 if source == "llm" else 0.45))
                non_family_tokens = [
                    token
                    for token in query_tokens
                    if token not in self._phrase_stopwords()
                    and token not in (color.split() if color else [])
                    and token not in (size.split() if size else [])
                    and _light_token_stem(token) not in {
                        _light_token_stem(family_token)
                        for family_token in self._product_family_tokens(task_context, task_description)
                    }
                ]
                unsupported_fraction = 1.0 - graph_support
                penalties = [
                    0.45 * max(0.0, 0.5 - family_coverage),
                    0.35 * (min(1.0, missing_strong_core / max(1, len(core_weights))) if core_weights else 0.0),
                    0.55 * min(1.0, len(non_family_tokens) * unsupported_fraction / 4.0),
                    0.30 * max(0.0, (len(query_tokens) - 8) / 8.0),
                    0.25 if len(query_tokens) <= 1 and source != "base" else 0.0,
                    0.20 if not has_variant and graph_support < 0.45 and required_evidence < 0.20 else 0.0,
                ]
                score = self._evidence_score(
                    [
                        (max(-1.0, compatibility), 0.7),
                        (family_coverage, 1.1),
                        (min(1.0, corpus_evidence), 1.0),
                        (graph_support, 0.8),
                        (required_evidence, 0.9),
                        (core_coverage, 0.8),
                        (constraint_coverage, 1.0),
                        (compactness, 0.6),
                        (source_support, 0.25),
                    ],
                    scale=2.6,
                    penalties=penalties,
                    offset=-0.01 * order,
                )
                order += 1
                candidates.append((score, order, query))
        candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
        threshold = -0.20 if not tried_queries else -0.45
        ranked = [query for score, _, query in candidates if score > threshold]
        return ranked[:limit]

    def _query_corpus_evidence(self, task_context: Dict[str, str], task_description: str, query: str) -> float:
        query_norm = canonicalize_action_string(query)
        if not query_norm:
            return 0.0
        query_tokens = [token for token in query_norm.split() if token and token not in self._phrase_stopwords()]
        if not query_tokens:
            return 0.0
        evidence_docs = []
        for source in [
            task_context.get("product_phrase", ""),
            task_context.get("query", ""),
            task_description,
            " ".join(task_context.get("required_terms", [])[:6]),
        ]:
            source_norm = canonicalize_action_string(source)
            if source_norm:
                evidence_docs.append(source_norm)
        graph_docs = []
        for _, node in self.graph.nodes(data=True):
            if node.get("env_name") != "webshop" or node.get("node_type") != "skill":
                continue
            if node.get("task_type") != task_context.get("task_type"):
                continue
            for query_example in node.get("query_examples", [])[:4]:
                graph_docs.append(canonicalize_action_string(query_example))
        evidence_docs.extend(graph_docs[:24])
        best_overlap = 0.0
        for doc in evidence_docs:
            if not doc:
                continue
            doc_tokens = set(doc.split())
            overlap = len(set(query_tokens) & doc_tokens) / max(1, len(set(query_tokens)))
            best_overlap = max(best_overlap, overlap)
        catalog_joint_support = 0.0
        sampled_entries = self.catalog_entries[:1000]
        query_token_set = set(query_tokens)
        for entry in sampled_entries:
            entry_tokens = set(entry.get("title_tokens", []) or []) | set(entry.get("query_norm", "").split())
            if not entry_tokens:
                continue
            overlap = len(query_token_set & entry_tokens) / max(1, len(query_token_set))
            catalog_joint_support = max(catalog_joint_support, overlap)
            if catalog_joint_support >= 1.0:
                break
        compactness = min(1.0, 6.0 / max(1.0, float(len(query_tokens))))
        family_coverage = self._query_family_coverage(task_context, task_description, query_norm)
        graph_support = self._query_graph_example_support(query_norm)
        return best_overlap + 0.65 * catalog_joint_support * compactness + 0.45 * family_coverage + 0.35 * graph_support

    def _graph_search_candidates(self, task_context: Dict[str, str], task_description: str, plan_state: Dict) -> List[str]:
        search_history = [canonicalize_action_string(query) for query in plan_state.get("search_history", []) if query]
        tried_queries = set(search_history)
        semantic_plan = plan_state.get("semantic_plan", {})
        graph_queries = self._graph_query_examples(task_context, task_description, plan_state)
        strict_family = len(search_history) < 1
        catalog_queries = self._catalog_query_candidates(task_context, task_description, strict_family=strict_family)
        bridge_queries = self._catalog_bridge_queries(task_context, task_description)
        base_queries = self._build_search_queries(task_context, task_description, semantic_plan=semantic_plan)
        variant_queries = self._variant_search_queries(
            task_context,
            task_description,
            include_size=bool(search_history),
        )
        llm_queries = plan_state.get("llm_queries", [])
        llm_query = plan_state.get("llm_query", "")
        prefer_llm = self._should_prefer_llm_query(task_context, semantic_plan)
        llm_source = [llm_query, *llm_queries] if prefer_llm else [*llm_queries, llm_query]
        semantic_core = canonicalize_action_string(semantic_plan.get("core_product", ""))
        semantic_core_queries = []
        if semantic_core:
            self._append_query(semantic_core_queries, semantic_core)
            color = canonicalize_action_string(task_context.get("color", ""))
            size = canonicalize_action_string(task_context.get("size", ""))
            if color:
                self._append_query(semantic_core_queries, " ".join([semantic_core, color]).strip())
            if color and size:
                self._append_query(semantic_core_queries, " ".join([semantic_core, color, size]).strip())
            elif size and search_history:
                self._append_query(semantic_core_queries, " ".join([semantic_core, size]).strip())
        if search_history:
            source_groups = [
                ("graph", semantic_core_queries[:4]),
                ("graph", variant_queries[:6]),
                ("bridge", bridge_queries[:6]),
                ("graph", graph_queries[:6]),
                ("catalog", catalog_queries[:6]),
                ("base", base_queries[:6]),
                ("llm", llm_source[:4]),
            ]
        else:
            source_groups = [
                ("graph", semantic_core_queries[:3]),
                ("graph", variant_queries[:4]),
                ("base", base_queries[:6]),
                ("graph", graph_queries[:6]),
                ("catalog", catalog_queries[:5]),
                ("llm", llm_source[:3]),
            ]

        filtered_queries = self._rank_webshop_search_sources(
            task_context,
            task_description,
            source_groups,
            tried_queries,
            limit=6,
        )
        if len(search_history) >= 2 and semantic_core_queries:
            annealed_queries = [query for query in semantic_core_queries if query and query not in tried_queries]
            filtered_queries = self._dedupe_actions(annealed_queries + filtered_queries)
        if not filtered_queries:
            fallback_queries = []
            relaxed_query = " ".join(part for part in [task_context.get("gender", ""), task_context.get("product_phrase", "")] if part).strip()
            self._append_query(fallback_queries, relaxed_query)
            self._append_query(fallback_queries, task_context.get("product_phrase", ""))
            for query in catalog_queries:
                self._append_query(fallback_queries, query)
            for query in graph_queries:
                self._append_query(fallback_queries, query)
            filtered_queries = [query for query in fallback_queries if query and query not in tried_queries]
        if not filtered_queries:
            for _, raw_queries in source_groups:
                for raw_query in raw_queries:
                    query = self._normalize_search_query(raw_query)
                    if query and query not in filtered_queries:
                        filtered_queries.append(query)

        candidates = [f"search[{query}]" for query in filtered_queries[:6] if query]
        deduped = []
        for action in candidates:
            if action not in deduped:
                deduped.append(action)
        return deduped[:6]

    def _graph_result_candidates(
        self,
        task_context: Dict[str, str],
        task_description: str,
        observation: str,
        clickables: List[str],
        visited_products: set,
        query_attempt: int,
        search_query_count: int,
        plan_state: Dict,
    ) -> List[str]:
        stage_action_types = self._current_stage_action_types(plan_state, observation)
        ranked = self._rank_result_candidates(task_context, task_description, observation, visited_products)
        ranked_asins = [candidate["asin"] for candidate in ranked]
        visible_asins = list(ranked_asins)
        for clickable in clickables:
            if (
                len(clickable) == 10
                and clickable.startswith("b")
                and clickable not in visible_asins
                and clickable not in visited_products
            ):
                visible_asins.append(clickable)

        primary_actions = []
        secondary_actions = []
        if not stage_action_types or "click_product" in stage_action_types:
            primary_actions.extend(f"click[{asin}]" for asin in visible_asins[:10])
        else:
            secondary_actions.extend(f"click[{asin}]" for asin in visible_asins[:4])

        if self.NEXT_TARGET in clickables:
            secondary_actions.append(self._click_action(self.NEXT_TARGET))
        if self.BACK_TARGET in clickables and query_attempt < max(0, search_query_count - 1):
            secondary_actions.append(self.BACK_ACTION)

        candidate_actions = primary_actions + secondary_actions
        return self._dedupe_actions(candidate_actions)[:8]

    def _result_candidate_evidence(
        self,
        task_context: Dict[str, str],
        task_description: str,
        observation: str,
        visited_products: set,
        semantic_plan: Optional[Dict] = None,
    ) -> str:
        ranked = self._rank_result_candidates(task_context, task_description, observation, visited_products, semantic_plan=semantic_plan)[:6]
        if not ranked:
            return ""
        lines = ["Candidate products:"]
        for candidate in ranked:
            lines.append(
                f"- click[{candidate['asin']}] => title={candidate['title']} | price={candidate['price_text']} | heuristic_score={candidate['score']:.2f}"
            )
        return "\n".join(lines)

    def _graph_detail_candidates(
        self,
        task_context: Dict[str, str],
        observation: str,
        available_actions: Dict,
        plan_state: Dict,
    ) -> List[str]:
        clickables = [click.lower() for click in available_actions.get("clickables", [])]
        stage_action_types = self._current_stage_action_types(plan_state, observation)
        if not stage_action_types:
            stage_action_types = {"select_size", "select_color", "inspect", "buy", "navigate"}
        selected_options = set(plan_state.get("selected_options", []))
        visited_navigation = set(plan_state.get("visited_navigation", []))
        prefer_select = bool({"select_size", "select_color"} & stage_action_types)
        prefer_inspect = "inspect" in stage_action_types
        prefer_nav = "navigate" in stage_action_types

        required_option_actions = []
        extra_option_actions = []
        seen_option_targets = set()
        required_targets = self._required_option_targets(task_context, clickables)
        missing_targets_without_exact_option = []
        for _, target in required_targets:
            if any(self._selected_option_matches_target(selected, target) for selected in selected_options):
                continue
            matched = self._match_clickable_exact(clickables, target)
            if not matched:
                missing_targets_without_exact_option.append(target)
                continue
            normalized = _normalize_webshop_option(matched)
            if normalized in selected_options:
                continue
            action = f"click[{matched}]"
            if action not in required_option_actions:
                required_option_actions.append(action)
                seen_option_targets.add(matched)

        if required_option_actions:
            return self._dedupe_actions(required_option_actions)[:6]

        if missing_targets_without_exact_option:
            recovery_actions = self._available_target_actions(clickables, self.NAV_TARGETS)
            if recovery_actions:
                return recovery_actions[:3]

        for clickable in clickables:
            if clickable in self.NON_OPTION_CLICK_TARGETS:
                continue
            if len(clickable) == 10 and clickable.startswith("b"):
                continue
            normalized = _normalize_webshop_option(clickable)
            if not normalized or normalized in selected_options or clickable in seen_option_targets:
                continue
            extra_option_actions.append(f"click[{clickable}]")

        inspect_actions = []
        for section in self.INSPECT_TARGETS:
            if section in clickables and section not in visited_navigation:
                inspect_actions.append(self._click_action(section))
        revisit_inspect_actions = [
            self._click_action(section)
            for section in self.INSPECT_TARGETS
            if section in clickables and section in visited_navigation
        ]

        nav_actions = self._available_target_actions(clickables, self.NAV_TARGETS)
        required_variants_satisfied = self._all_required_options_satisfied(
            task_context,
            clickables,
            selected_options,
        )

        candidate_actions = []
        if prefer_select and not required_variants_satisfied:
            candidate_actions.extend(required_option_actions)
            candidate_actions.extend(extra_option_actions)
        if prefer_inspect:
            candidate_actions.extend(inspect_actions)
        if prefer_nav:
            candidate_actions.extend(nav_actions)
        candidate_actions.extend(action for action in required_option_actions if action not in candidate_actions)
        if not required_variants_satisfied:
            candidate_actions.extend(action for action in extra_option_actions if action not in candidate_actions)
        candidate_actions.extend(action for action in inspect_actions if action not in candidate_actions)
        candidate_actions.extend(action for action in revisit_inspect_actions if action not in candidate_actions)
        candidate_actions.extend(action for action in nav_actions if action not in candidate_actions)
        return self._dedupe_actions(candidate_actions)[:12]

    @staticmethod
    def _format_constraints(task_context: Dict) -> str:
        parts = []
        product_phrase = task_context.get("product_phrase") or task_context.get("product_hint", "")
        if product_phrase:
            parts.append(f"product={product_phrase}")
        if task_context.get("gender"):
            parts.append(f"gender={task_context['gender']}")
        for key in ("color", "size"):
            if task_context.get(key):
                parts.append(f"{key}={task_context[key]}")
        for key, value in task_context.get("attribute_constraints", {}).items():
            if key in {"color", "size"}:
                continue
            parts.append(f"{key}={value}")
        if task_context.get("required_terms"):
            parts.append(f"required_terms={', '.join(task_context['required_terms'][:4])}")
        if task_context.get("price_upper"):
            parts.append(f"price_upper={task_context['price_upper']}")
        return "; ".join(parts) if parts else "no structured constraints extracted"

    @staticmethod
    def _extract_segments(observation: str) -> List[str]:
        return [segment.strip().strip("'") for segment in observation.split(" [SEP] ") if segment.strip()]

    @staticmethod
    def _extract_total_results(observation: str) -> int:
        match = re.search(r"total results:\s*(\d+)", observation.lower())
        return int(match.group(1)) if match else -1

    @staticmethod
    def _parse_price_range(text: str) -> Tuple[Optional[float], Optional[float]]:
        amounts = [float(value) for value in re.findall(r"\$([0-9]+(?:\.[0-9]+)?)", text)]
        if not amounts:
            return None, None
        if len(amounts) == 1:
            return amounts[0], amounts[0]
        return min(amounts), max(amounts)

    @staticmethod
    def _extract_result_candidates(observation: str) -> List[Dict[str, str]]:
        segments = WebshopSkillGraphAgent._extract_segments(observation)
        candidates = []
        for index, segment in enumerate(segments):
            lowered = segment.lower()
            if len(segment) == 10 and lowered.startswith('b'):
                title = segments[index + 1] if index + 1 < len(segments) else ''
                price = segments[index + 2] if index + 2 < len(segments) else ''
                price_min, price_max = WebshopSkillGraphAgent._parse_price_range(price)
                candidates.append(
                    {
                        'asin': lowered,
                        'title': title,
                        'price_text': price,
                        'price_min': price_min,
                        'price_max': price_max,
                    }
                )
        return candidates

    @staticmethod
    def _extract_page_info(observation: str) -> Dict[str, int]:
        lowered = observation.lower()
        page_match = re.search(r'page\s+(\d+)\s+\(total results:\s*(\d+)\)', lowered)
        if not page_match:
            return {'page': -1, 'total': -1}
        return {'page': int(page_match.group(1)), 'total': int(page_match.group(2))}

    @staticmethod
    def _is_search_friendly_term(term: str) -> bool:
        normalized = canonicalize_action_string(term)
        if not normalized:
            return False
        if re.search(r"\d", normalized):
            return False
        return len(normalized.split()) <= 3

    def _is_low_recall_search_term(self, term: str) -> bool:
        normalized = canonicalize_action_string(term)
        if not normalized:
            return True
        tokens = self._webshop_informative_tokens(normalized)
        if not tokens:
            return True
        if re.search(r"\d", normalized):
            return True
        if len(tokens) > 4:
            return True
        specificity = sum(self._catalog_token_specificity(token) for token in set(tokens)) / max(1, len(set(tokens)))
        graph_support = self._query_graph_example_support(normalized)
        catalog_support = max(
            self.webshop_catalog_ngram_df.get("title", {}).get(normalized, 0),
            self.webshop_catalog_ngram_df.get("query", {}).get(normalized, 0),
        )
        return specificity < 1.45 and graph_support < 0.25 and catalog_support <= 1

    def _search_discriminators(self, task_context: Dict[str, str]) -> List[str]:
        outputs = []
        for term in task_context.get("required_terms", []):
            normalized = canonicalize_action_string(term)
            if not normalized or self._is_low_recall_search_term(normalized):
                continue
            if normalized not in outputs:
                outputs.append(normalized)
        for key, value in task_context.get("attribute_constraints", {}).items():
            if key in {"size", "color"}:
                continue
            normalized = canonicalize_action_string(value)
            if not normalized or self._is_low_recall_search_term(normalized):
                continue
            if normalized not in outputs:
                outputs.append(normalized)
        return outputs[:3]

    @staticmethod
    def _append_query(queries: List[str], query: str) -> None:
        normalized = WebshopSkillGraphAgent._normalize_search_query(query)
        if normalized and normalized not in queries:
            queries.append(normalized)

    @staticmethod
    def _normalize_search_query(query: str) -> str:
        normalized = canonicalize_action_string(query)
        if not normalized:
            return ""
        normalized = re.sub(r"\b(men|women|girls|boys)\s+s\b", r"\1", normalized)
        tokens = [
            token for token in normalized.split()
            if token and "constraint" not in token and token not in {"query", "price"}
        ]
        deduped = []
        for token in tokens:
            if deduped and deduped[-1] == token:
                continue
            deduped.append(token)
        normalized = " ".join(deduped)
        normalized = re.sub(r"\b(men|women|girls|boys)\b\s+\b(men|women|girls|boys)\b", r"\1", normalized)
        return normalized.strip()

    @staticmethod
    def _budget_value(task_context: Dict[str, str]) -> Optional[float]:
        try:
            return float(task_context["price_upper"]) if task_context.get("price_upper") else None
        except Exception:
            return None

    @staticmethod
    def _price_hard_mismatch(price_min: Optional[float], budget: Optional[float]) -> bool:
        return price_min is not None and budget is not None and price_min > budget

    @staticmethod
    def _detail_page_price_range(observation: str) -> Tuple[Optional[float], Optional[float]]:
        for segment in WebshopSkillGraphAgent._extract_segments(observation):
            if segment.lower().startswith("price:"):
                return WebshopSkillGraphAgent._parse_price_range(segment)
        return None, None

    def _candidate_score(
        self,
        task_context: Dict[str, str],
        candidate: Dict,
        semantic_plan: Optional[Dict] = None,
        task_description: str = "",
    ) -> float:
        title_norm = canonicalize_action_string(candidate["title"])
        query = task_context.get("query", "")
        description_text = task_description or query
        product_terms = self._extract_product_terms(task_context, description_text)
        family_tokens = self._product_family_tokens(task_context, description_text)
        budget = self._budget_value(task_context)
        entry = self.catalog_entries_by_asin.get(candidate.get("asin", ""))
        semantic_plan = semantic_plan or {}
        core_weights = self._product_core_token_weights(task_context, description_text, semantic_plan)
        entry_query = ""
        entry_doc = ""
        if entry is not None:
            entry_query = entry.get("query_norm", "")
            entry_doc = " ".join(
                part
                for part in [
                    entry.get("title_norm", ""),
                    entry.get("query_norm", ""),
                    entry.get("category_norm", ""),
                    entry.get("attributes_text", ""),
                ]
                if part
            )
        title_core_coverage = self._core_coverage_from_text(core_weights, title_norm)
        entry_core_coverage = self._core_coverage_from_text(core_weights, entry_doc)
        core_coverage = max(title_core_coverage, entry_core_coverage)
        missing_strong_core = min(
            self._missing_strong_core_tokens(core_weights, title_norm),
            self._missing_strong_core_tokens(core_weights, entry_doc),
        )
        family_match = self._title_family_match_score(task_context, description_text, candidate["title"])
        title_tokens = set(title_norm.split())
        family_overlap = len(family_tokens & title_tokens) / max(1, len(family_tokens)) if family_tokens else 1.0
        core_product = canonicalize_action_string(semantic_plan.get("core_product", ""))
        semantic_alias_terms = [
            canonicalize_action_string(term)
            for term in [core_product, *semantic_plan.get("product_aliases", [])[:4]]
            if canonicalize_action_string(term)
        ]
        alias_support = max(
            [lexical_overlap(term, title_norm) for term in semantic_alias_terms] + [0.0]
        )
        product_support = max(
            [lexical_overlap(canonicalize_action_string(term), title_norm) for term in product_terms if canonicalize_action_string(term)]
            + [0.0]
        )
        if any(canonicalize_action_string(term) in title_norm for term in product_terms if canonicalize_action_string(term)):
            product_support = max(product_support, 1.0)
        task_evidence = {"task_overlap": 0.0, "required_hit_rate": 0.0, "attribute_hit_rate": 0.0}
        variant_support = {"size_support": 0.0, "color_support": 0.0, "attribute_support": 0.0, "size_exact": 0.0, "color_exact": 0.0, "attribute_exact": 0.0}
        if entry is not None:
            task_evidence = self._catalog_entry_task_evidence(entry, task_context, description_text, semantic_plan)
            variant_support = self._catalog_entry_variant_support(entry, task_context)
        query_support = max(
            lexical_overlap(query, title_norm) if query else 0.0,
            lexical_overlap(query, entry_query) if query and entry_query else 0.0,
        )
        required_terms = [
            canonicalize_action_string(term)
            for term in (
                list(task_context.get("required_terms", []) or [])
                + list(semantic_plan.get("must_have_terms", []) or [])
                + list(semantic_plan.get("soft_terms", []) or [])
            )
            if canonicalize_action_string(term)
        ]
        evidence_text = " ".join(part for part in [title_norm, entry_doc] if part)
        term_support = 1.0 if not required_terms else sum(
            1.0
            for term in required_terms[:12]
            if term in evidence_text or lexical_overlap(term, evidence_text) >= 0.28
        ) / max(1, len(required_terms[:12]))
        variant_values = [
            value
            for value in [
                variant_support.get("size_support", 0.0),
                variant_support.get("color_support", 0.0),
                variant_support.get("attribute_support", 0.0),
            ]
            if value or task_context.get("size") or task_context.get("color") or task_context.get("attribute_constraints")
        ]
        variant_score = sum(variant_values) / max(1, len(variant_values)) if variant_values else 1.0
        task_type_support = 1.0
        title_task_type = infer_webshop_task_type(candidate["title"])
        if task_context.get("task_type") and title_task_type not in {"other", task_context["task_type"]}:
            task_type_support = 0.0
        penalties = []
        if self._query_gender_conflict(task_context, title_norm) or (entry_query and self._query_gender_conflict(task_context, entry_query)):
            penalties.append(1.0)
        if core_weights:
            penalties.append(min(1.0, missing_strong_core / max(1, len(core_weights))))
            if core_coverage < 0.35:
                penalties.append(0.45)
        avoid_terms = [canonicalize_action_string(term) for term in semantic_plan.get("avoid_terms", [])[:4]]
        avoid_hits = sum(1 for term in avoid_terms if term and term in evidence_text)
        if avoid_hits:
            penalties.append(min(1.0, avoid_hits / max(1, len(avoid_terms))))
        if self._price_hard_mismatch(candidate.get("price_min"), budget):
            penalties.append(0.85)
        return self._evidence_score(
            [
                (query_support, 0.9),
                (max(0.0, family_match), 0.8),
                (family_overlap, 0.7),
                (product_support, 1.0),
                (alias_support, 0.5),
                (core_coverage, 1.2),
                (task_evidence["task_overlap"], 0.9),
                (task_evidence["required_hit_rate"], 1.1),
                (task_evidence["attribute_hit_rate"], 0.7),
                (term_support, 1.0),
                (variant_score, 1.0),
                (task_type_support, 0.4),
            ],
            scale=4.6,
            penalties=penalties,
            penalty_scale=1.4,
        )

    def _result_page_requires_rewrite(
        self,
        task_context: Dict[str, str],
        task_description: str,
        ranked_candidates: List[Dict],
        total_results: int,
        query_attempt: int,
        search_query_count: int,
        plan_state: Dict,
    ) -> Optional[str]:
        if not ranked_candidates:
            return None
        if total_results < 0:
            return None
        best = ranked_candidates[0]
        best_entry = self.catalog_entries_by_asin.get(best.get("asin", ""))
        fit_type = task_context.get("attribute_constraints", {}).get("fit type", "")
        requested_variant_keys = [key for key in ("size", "color") if task_context.get(key)]
        if fit_type:
            requested_variant_keys.append("fit_type")
        core_weights = self._product_core_token_weights(task_context, task_description, plan_state.get("semantic_plan", {}))
        best_entry_text = ""
        if best_entry is not None:
            best_entry_text = " ".join(
                part
                for part in [
                    best_entry.get("title_norm", ""),
                    best_entry.get("query_norm", ""),
                    best_entry.get("category_norm", ""),
                ]
                if part
            )
        best_core_coverage = max(
            self._core_coverage_from_text(core_weights, best.get("title", "")),
            self._core_coverage_from_text(core_weights, best_entry_text),
        )
        variant_inventory_missing = bool(
            requested_variant_keys
            and best_entry is not None
            and any(not best_entry.get(f"{key}_options") for key in requested_variant_keys)
        )
        low_confidence = best.get("score", 0.0) < 1.0
        weak_variant_match = total_results <= 2 and variant_inventory_missing and best.get("score", 0.0) < 1.5
        if best_core_coverage >= 0.68 and best.get("score", 0.0) >= 0.4:
            low_confidence = False
            weak_variant_match = False
        if not low_confidence and not weak_variant_match:
            return None
        if query_attempt >= 2:
            return None

        search_history = set(plan_state.get("search_history", []))
        for action in self._graph_search_candidates(task_context, task_description, plan_state):
            if not action.startswith("search[") or not action.endswith("]"):
                continue
            query = action[7:-1]
            if query and query not in search_history:
                return query
        prefer_llm_query = self._should_prefer_llm_query(task_context, plan_state.get("semantic_plan", {}))
        catalog_choice = self._llm_catalog_query_choice(task_description, task_context=task_context, plan_state=plan_state) if prefer_llm_query else ""
        if catalog_choice and catalog_choice not in search_history:
            return catalog_choice
        query_hint = ""
        if prefer_llm_query:
            query_hint = next(
                (
                    query
                    for query in self._llm_search_queries(task_description, task_context=task_context, plan_state=plan_state)
                    if query and query not in search_history
                ),
                "",
            )
        if query_hint and query_hint not in search_history:
            return query_hint
        for query in self._catalog_query_candidates(task_context, task_description, limit=6):
            if query and query not in search_history:
                return query
        for query in self._graph_query_examples(task_context, task_description, plan_state):
            if query and query not in search_history:
                return query
        if not query_hint:
            for query_hint in self._llm_search_queries(task_description, task_context=task_context, plan_state=plan_state):
                if query_hint and query_hint not in search_history:
                    return query_hint
        if query_attempt < max(0, search_query_count - 1):
            return ""
        return None

    def _rank_result_candidates(
        self,
        task_context: Dict[str, str],
        task_description: str,
        observation: str,
        visited_products: set,
        semantic_plan: Optional[Dict] = None,
    ) -> List[Dict]:
        ranked = []
        for candidate in self._extract_result_candidates(observation):
            asin = candidate["asin"]
            if asin in visited_products:
                continue
            candidate = dict(candidate)
            candidate["score"] = self._candidate_score(
                task_context,
                candidate,
                semantic_plan=semantic_plan,
                task_description=task_description,
            )
            core_weights = self._product_core_token_weights(task_context, task_description, semantic_plan)
            entry = self.catalog_entries_by_asin.get(candidate.get("asin", ""))
            entry_text = ""
            if entry is not None:
                entry_text = " ".join(
                    part
                    for part in [
                        entry.get("title_norm", ""),
                        entry.get("query_norm", ""),
                        entry.get("category_norm", ""),
                    ]
                    if part
                )
            candidate["core_coverage"] = max(
                self._core_coverage_from_text(core_weights, candidate.get("title", "")),
                self._core_coverage_from_text(core_weights, entry_text),
            )
            ranked.append(candidate)
        ranked.sort(key=lambda item: item["score"], reverse=True)
        return ranked

    @staticmethod
    def _combined_evidence_text(observation: str, plan_state: Dict) -> str:
        parts = [observation]
        parts.append(plan_state.get("last_result_candidate_catalog_evidence", ""))
        parts.extend(plan_state.get("detail_evidence_text", []))
        return " ".join(part for part in parts if part)

    @staticmethod
    def _constraint_evidence_hits(task_context: Dict[str, str], text: str) -> List[str]:
        normalized_text = canonicalize_action_string(text)
        hits = []
        for term in task_context.get("required_terms", [])[:6]:
            term_norm = canonicalize_action_string(term)
            if term_norm and term_norm in normalized_text:
                hits.append(term)
        for key, value in task_context.get("attribute_constraints", {}).items():
            if key in {"size", "color"}:
                continue
            value_norm = canonicalize_action_string(value)
            if value_norm and value_norm in normalized_text and value not in hits:
                hits.append(value)
        return hits

    def _llm_detail_assessment(
        self,
        task_description: str,
        task_context: Dict[str, str],
        observation: str,
        plan_state: Dict,
    ) -> Dict:
        cached_key = canonicalize_action_string(observation)[:1200] + "||" + ",".join(sorted(plan_state.get("selected_options", [])))
        cached = plan_state.get("detail_assessment_cache", {})
        if cached_key in cached:
            return cached[cached_key]
        if plan_state.get("llm_calls", 0) >= self.max_llm_calls_per_episode:
            return {}
        title = self._detail_page_title(observation)
        combined_evidence = self._combined_evidence_text(observation, plan_state)
        prompt = self._build_webshop_detail_assessment_prompt(
            task_description=task_description,
            task_context=task_context,
            selected_options=sorted(plan_state.get("selected_options", [])),
            title=title,
            combined_evidence=combined_evidence,
        )
        response = self.llm.chat([{"role": "user", "content": prompt}], temperature=0.0, max_tokens=180).strip()
        plan_state["llm_calls"] = plan_state.get("llm_calls", 0) + 1
        payload = self._extract_json_payload(response)
        if not isinstance(payload, dict):
            payload = {}
        assessment = {
            "product_match": bool(payload.get("product_match", False)),
            "constraints_satisfied": [str(x) for x in (payload.get("constraints_satisfied", []) or [])][:8],
            "constraints_violated": [str(x) for x in (payload.get("constraints_violated", []) or [])][:8],
            "constraints_unknown": [str(x) for x in (payload.get("constraints_unknown", []) or [])][:8],
            "variant_ready": bool(payload.get("variant_ready", False)),
            "recommendation": str(payload.get("recommendation", "")).strip().lower(),
        }
        cached[cached_key] = assessment
        plan_state["detail_assessment_cache"] = cached
        return assessment

    def _passes_buy_gate(self, task_context: Dict[str, str], observation: str, plan_state: Dict) -> bool:
        combined_text = self._combined_evidence_text(observation, plan_state)
        price_min, _ = self._detail_page_price_range(observation)
        budget = self._budget_value(task_context)
        if self._price_hard_mismatch(price_min, budget):
            return False

        evidence_hits = self._constraint_evidence_hits(task_context, combined_text)
        required_variants = self._required_option_targets(
            task_context,
            [click.lower() for click in self._extract_segments(observation)],
        )
        selected_options = set(plan_state.get("selected_options", []))
        for _, target in required_variants:
            normalized_target = _normalize_webshop_option(target)
            matched_variant = False
            for selected in selected_options:
                if not selected:
                    continue
                if self._selected_option_matches_target(selected, normalized_target):
                    matched_variant = True
                    break
            if normalized_target and not matched_variant:
                return False
        if self._missing_catalog_supported_options(task_context, selected_options, plan_state):
            return False

        candidate_score = float(plan_state.get("last_result_candidate_score", 0.0) or 0.0)
        core_coverage = float(plan_state.get("last_result_candidate_core_coverage", 0.0) or 0.0)
        if not task_context.get("required_terms"):
            return True
        detail_ok = self._detail_page_is_viable(task_context, task_context.get("query", ""), combined_text)
        confidence = self._weighted_mean(
            [
                (min(1.0, candidate_score / 3.0), 1.2),
                (core_coverage, 1.0),
                (1.0 if detail_ok else 0.0, 0.9),
                (min(1.0, len(evidence_hits) / max(1, len(task_context.get("required_terms", []) or [1]))), 0.8),
            ]
        )
        if confidence >= 0.68 and (detail_ok or evidence_hits or candidate_score >= 2.6):
            return True
        if confidence >= 0.55 and plan_state.get("query_attempt", 0) < 2:
            return len(evidence_hits) >= 1
        assessment = self._llm_detail_assessment(task_context.get("query", ""), task_context, observation, plan_state)
        if assessment:
            if not assessment.get("product_match", False):
                if not assessment.get("constraints_satisfied"):
                    return False
            if assessment.get("constraints_violated"):
                return False
            if not assessment.get("variant_ready", False):
                return False
            if assessment.get("recommendation") == "back":
                if not assessment.get("constraints_satisfied"):
                    return False
            if assessment.get("recommendation") == "buy":
                return True
            if assessment.get("constraints_satisfied"):
                return True
        return len(evidence_hits) >= 1

    def _recent_variant_satisfied(self, task_context: Dict[str, str], plan_state: Dict) -> bool:
        recent_actions = [action.lower() for action in plan_state.get("recent_actions", [])[-6:]]
        if not recent_actions:
            return False
        for _, target in self._variant_targets(task_context):
            normalized_target = _normalize_webshop_option(target)
            if not normalized_target:
                continue
            matched_recent = False
            for action in recent_actions:
                if not action.startswith("click[") or not action.endswith("]"):
                    continue
                clicked = _normalize_webshop_option(action[6:-1])
                if clicked == normalized_target:
                    matched_recent = True
                    break
            if not matched_recent:
                return False
        return True

    def _webshop_zero_result_refine_action(
        self,
        task_description: str,
        task_context: Dict[str, str],
        observation: str,
        available_actions: Dict,
        plan_state: Dict,
        query_attempt: int,
        queries: List[str],
    ) -> Optional[Dict]:
        clickables = [click.lower() for click in available_actions.get("clickables", [])]
        if "back to search" not in clickables:
            return None

        llm_query = plan_state.get("llm_query", "")
        llm_queries = plan_state.get("llm_queries", [])

        need_feedback_query = False
        if plan_state.get("pending_search_rewrite", False) and not llm_query:
            need_feedback_query = True
        elif not llm_query and query_attempt >= 1:
            need_feedback_query = True
        if need_feedback_query:
            graph_queries = self._graph_query_examples(task_context, task_description, plan_state)
            catalog_queries = self._catalog_query_candidates(task_context, task_description, limit=6)
            search_history = set(plan_state.get("search_history", []))
            query_hint = next((query for query in catalog_queries if query and query not in search_history), "")
            if not query_hint:
                query_hint = next((query for query in graph_queries if query and query not in search_history), "")
            if query_hint:
                self._set_webshop_rewrite_query(plan_state, query_hint)
                return self._webshop_simple_action("click[back to search]", "graph_refine_search")

            if query_attempt >= 3 and plan_state.get("llm_calls", 0) < self.max_llm_calls_per_episode:
                query_hint = next(
                    (
                        query
                        for query in self._llm_search_queries(task_description, task_context=task_context, plan_state=plan_state)
                        if query and query not in search_history
                    ),
                    "",
                )
            if query_hint:
                self._set_webshop_rewrite_query(plan_state, query_hint)
                return self._webshop_simple_action("click[back to search]", "graph_refine_search")

        if query_attempt < len(queries) - 1:
            for query in self._variant_search_queries(task_context, task_description, include_size=True):
                if query and query not in set(plan_state.get("search_history", [])):
                    self._set_webshop_rewrite_query(plan_state, query)
                    return self._webshop_simple_action("click[back to search]", "graph_refine_search")
            edge_action = self._edge_guided_webshop_action(task_context, available_actions, plan_state)
            if edge_action:
                return self._webshop_simple_action(edge_action, "graph_refine_search")
            return self._webshop_simple_action("click[back to search]", "graph_refine_search")

        if query_attempt >= 3 and not llm_queries and plan_state.get("llm_calls", 0) < self.max_llm_calls_per_episode:
            plan_state["llm_queries"] = self._llm_search_queries(task_description, task_context=task_context, plan_state=plan_state)
            return self._webshop_simple_action("click[back to search]", "graph_refine_search")

        return None

    @staticmethod
    def _mark_rejected_product(observation: str, plan_state: Dict) -> None:
        title = WebshopSkillGraphAgent._detail_page_title(observation)
        if not title:
            return
        titles = plan_state.setdefault("rejected_titles", [])
        if title not in titles:
            titles.append(title)
        plan_state["rejected_titles"] = titles[-6:]
        rejected_details = plan_state.setdefault("rejected_detail_evidence", [])
        rejected_details.append(
            {
                "title": title,
                "query": (plan_state.get("search_history", []) or [""])[-1],
                "selected_options": sorted(set(plan_state.get("selected_options", []))),
            }
        )
        plan_state["rejected_detail_evidence"] = rejected_details[-6:]
        plan_state["pending_search_rewrite"] = True

    @staticmethod
    def _match_clickable(clickables: List[str], target: str) -> Optional[str]:
        target_norm = _normalize_webshop_option(target)
        for clickable in clickables:
            if _webshop_option_exact_match(clickable, target_norm):
                return clickable
        best = None
        best_score = 0.0
        target_alpha = _variant_alpha_stem(target_norm)
        target_no_digits = re.sub(r"\d+", " ", target_norm).strip()
        for clickable in clickables:
            norm = _normalize_webshop_option(clickable)
            norm_alpha = _variant_alpha_stem(norm)
            norm_no_digits = re.sub(r"\d+", " ", norm).strip()
            score = max(
                _similarity(norm, target_norm),
                1.0 if target_alpha and norm_alpha and target_alpha == norm_alpha else 0.0,
                0.95 if target_no_digits and norm_no_digits and target_no_digits == norm_no_digits else 0.0,
            )
            if score > best_score:
                best_score = score
                best = clickable
        return best if best_score >= 0.86 else None

    @staticmethod
    def _match_clickable_exact(clickables: List[str], target: str) -> Optional[str]:
        target_norm = _normalize_webshop_option(target)
        if not target_norm:
            return None
        for clickable in clickables:
            if _webshop_option_exact_match(clickable, target_norm):
                return clickable
        return None

    @staticmethod
    def _extract_gender(task_description: str) -> str:
        lowered = task_description.lower()
        if "women" in lowered:
            return "women"
        if "men" in lowered:
            return "men"
        if "girls" in lowered:
            return "girls"
        if "boys" in lowered:
            return "boys"
        return ""

    def _catalog_supported_search_phrase(self, task_context: Dict[str, str], task_description: str) -> str:
        text = canonicalize_action_string(task_context.get("query", "") or task_description)
        if not text:
            return ""
        blocked = self._phrase_stopwords()
        for value in [
            task_context.get("size", ""),
            task_context.get("color", ""),
            task_context.get("price_upper", ""),
            *list((task_context.get("attribute_constraints", {}) or {}).values()),
        ]:
            blocked.update(canonicalize_action_string(str(value)).split())
        tokens = [
            token
            for token in text.split()
            if token and token not in blocked and not re.fullmatch(r"\d+(?:\.\d+)?", token)
        ]
        if not tokens:
            return ""
        best_phrase = ""
        best_score = -999.0
        for n in range(2, min(6, len(tokens)) + 1):
            for start in range(0, len(tokens) - n + 1):
                phrase_tokens = tokens[start:start + n]
                phrase = " ".join(phrase_tokens)
                title_support = self.webshop_catalog_ngram_df.get("title", {}).get(phrase, 0)
                query_support = self.webshop_catalog_ngram_df.get("query", {}).get(phrase, 0)
                if not title_support and not query_support:
                    continue
                graph_support = self._query_graph_example_support(phrase)
                specificity = sum(self._catalog_token_specificity(token) for token in set(phrase_tokens)) / max(1, len(set(phrase_tokens)))
                phrase_coverage = self._core_coverage_from_text({token: 1.0 for token in phrase_tokens}, text)
                score = self._weighted_mean(
                    [
                        (min(1.0, math.log1p(title_support + query_support) / 3.0), 1.0),
                        (graph_support, 0.7),
                        (min(1.0, specificity / 5.0), 0.5),
                        (min(1.0, n / 4.0), 0.25),
                        (phrase_coverage, 0.8),
                    ]
                )
                if score > best_score:
                    best_score = score
                    best_phrase = phrase
        return best_phrase

    def _extract_core_product_query(self, task_context: Dict[str, str], task_description: str) -> str:
        supported_phrase = self._catalog_supported_search_phrase(task_context, task_description)
        resolved_phrase = self._resolved_product_phrase(task_context, task_description)
        anchored_phrase = self._gender_anchored_product_phrase(task_context, task_description)
        parsed_product_tokens = set(canonicalize_action_string(task_context.get("product_phrase", "")).split())
        resolved_tokens = set(canonicalize_action_string(resolved_phrase).split())
        supported_tokens = set(canonicalize_action_string(supported_phrase).split())
        anchored_tokens = set(canonicalize_action_string(anchored_phrase).split())
        anchored_without_gender = anchored_tokens - {"men", "women", "girls", "boys"}
        supported_without_gender = supported_tokens - {"men", "women", "girls", "boys"}
        supported_specificity = sum(self._catalog_token_specificity(token) for token in supported_without_gender)
        anchored_specificity = sum(self._catalog_token_specificity(token) for token in anchored_without_gender)
        if anchored_phrase and anchored_without_gender & (parsed_product_tokens | resolved_tokens):
            raw_text = anchored_phrase
        elif supported_phrase and anchored_phrase and supported_without_gender <= anchored_without_gender:
            raw_text = anchored_phrase
        elif (
            anchored_phrase
            and anchored_without_gender
            and (
                not supported_phrase
                or len(supported_without_gender & anchored_without_gender) >= 1
                or anchored_specificity >= supported_specificity + 1.0
            )
        ):
            raw_text = anchored_phrase
        elif resolved_phrase and resolved_tokens & parsed_product_tokens:
            raw_text = resolved_phrase
        elif supported_phrase and (
            self._query_graph_example_support(supported_phrase) > self._query_graph_example_support(resolved_phrase) + 0.35
            or not resolved_phrase
        ):
            raw_text = supported_phrase
        else:
            raw_text = resolved_phrase or supported_phrase or task_context.get("query", "") or task_description
        normalized = canonicalize_action_string(raw_text)
        normalized = re.split(r"\bwith\b|\bfor\b|\bprice lower than\b", normalized, maxsplit=1)[0]
        stop_tokens = self._phrase_stopwords() | {"men", "women", "girls", "boys"}
        tokens = [
            token
            for token in normalized.split()
            if token not in stop_tokens and not re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", token)
        ]
        if not tokens:
            tokens = [
                token
                for token in canonicalize_action_string(task_context.get("task_type", "").replace("_", " ")).split()
                if token and token != "other"
            ]
        matched = " ".join(tokens[:6]).strip()
        gender = task_context.get("gender") or WebshopSkillGraphAgent._extract_gender(task_description)
        return " ".join(part for part in [gender, matched] if part).strip()

    def _variant_search_queries(
        self,
        task_context: Dict[str, str],
        task_description: str,
        include_size: bool = False,
    ) -> List[str]:
        gender = task_context.get("gender") or self._extract_gender(task_description)
        core_query = self._extract_core_product_query(task_context, task_description)
        core_without_gender = " ".join(
            token
            for token in canonicalize_action_string(core_query).split()
            if token not in {"men", "women", "girls", "boys"}
        )
        product_phrases = []
        raw_phrases = [core_without_gender, self._resolved_product_phrase(task_context, task_description)]
        if include_size:
            raw_phrases.append(task_context.get("product_phrase", ""))
        for phrase in raw_phrases:
            normalized = canonicalize_action_string(phrase)
            if normalized and normalized not in product_phrases:
                product_phrases.append(normalized)
        variants = []
        variant_keys = ("color", "size") if include_size else ("color",)
        for key in variant_keys:
            value = canonicalize_action_string(task_context.get(key, ""))
            if value and self._is_search_friendly_term(value):
                variants.append(value)
        queries = []
        for product in product_phrases[:3]:
            self._append_query(queries, " ".join(part for part in [gender, product] if part).strip())
            for variant in variants:
                self._append_query(queries, " ".join(part for part in [gender, product, variant] if part).strip())
            if len(variants) >= 2:
                self._append_query(queries, " ".join(part for part in [gender, product, variants[0], variants[1]] if part).strip())
        ranked = sorted(
            queries,
            key=lambda query: (
                self._query_graph_example_support(query),
                self._query_required_evidence_score(task_context, query),
                -len(query.split()),
            ),
            reverse=True,
        )
        return ranked[:6]

    def _extract_product_terms(self, task_context: Dict[str, str], task_description: str) -> List[str]:
        terms = []
        resolved_phrase = self._resolved_product_phrase(task_context, task_description)
        core_query = self._extract_core_product_query(task_context, task_description)
        for raw_term in [
            resolved_phrase,
            task_context.get("product_phrase", ""),
            core_query,
            canonicalize_action_string(task_context.get("query", "")).split(" with ", 1)[0],
            task_context.get("task_type", "").replace("_", " "),
        ]:
            term = canonicalize_action_string(raw_term)
            if not term or term == "other":
                continue
            if task_context.get("gender"):
                term = canonicalize_action_string(term.replace(task_context["gender"], " "))
            term = " ".join(token for token in term.split() if token not in {"find", "me"})
            if term and term not in terms:
                terms.append(term)
        return terms[:4]

    @staticmethod
    def _detail_page_title(observation: str) -> str:
        segments = WebshopSkillGraphAgent._extract_segments(observation)
        if "Price:" in observation:
            for index, segment in enumerate(segments):
                if segment.startswith("Price:") and index > 0:
                    return segments[index - 1].lower()
        return ""

    @staticmethod
    def _observation_supports_terms(observation: str, product_terms: List[str]) -> bool:
        normalized_obs = canonicalize_action_string(observation)
        for term in product_terms:
            term_norm = canonicalize_action_string(term)
            if term_norm and term_norm in normalized_obs:
                return True
        return False

    def _title_family_match_score(self, task_context: Dict[str, str], task_description: str, title: str) -> float:
        resolved_phrase = canonicalize_action_string(self._resolved_product_phrase(task_context, task_description))
        return self._phrase_alignment_score(resolved_phrase, title)

    def _detail_page_is_viable(self, task_context: Dict[str, str], task_description: str, observation: str) -> bool:
        title = self._detail_page_title(observation)
        product_terms = self._extract_product_terms(task_context, task_description)
        if not product_terms:
            return True
        if not title:
            return self._observation_supports_terms(observation, product_terms)
        normalized_title = canonicalize_action_string(title)
        for term in product_terms:
            term_norm = canonicalize_action_string(term)
            if term_norm and term_norm in normalized_title:
                return True
        if self._observation_supports_terms(observation, product_terms):
            return True
        return False

    def _detail_page_soft_viable(self, task_context: Dict[str, str], task_description: str, observation: str) -> bool:
        title = self._detail_page_title(observation)
        if not title:
            return False
        query_text = canonicalize_action_string(task_context.get("product_phrase", "") or task_description)
        return _similarity(query_text, canonicalize_action_string(title)) >= 0.35

    def _build_search_queries(
        self,
        task_context: Dict[str, str],
        task_description: str,
        semantic_plan: Optional[Dict] = None,
    ) -> List[str]:
        queries: List[str] = []
        semantic_plan = semantic_plan or {}
        core_query = self._extract_core_product_query(task_context, task_description)
        resolved_phrase = self._resolved_product_phrase(task_context, task_description)
        gender = task_context.get("gender") or self._extract_gender(task_description)
        search_discriminators = self._search_discriminators(task_context)
        strict_query = task_context.get("query", "")
        non_variant_attributes = [
            value
            for key, value in (task_context.get("attribute_constraints", {}) or {}).items()
            if key not in {"size", "color"} and value
        ]
        product_phrase = canonicalize_action_string(resolved_phrase or task_context.get("product_phrase", ""))
        product_tokens = [token for token in product_phrase.split() if token not in self._phrase_stopwords()]

        query_sources: List[str] = [
            " ".join(part for part in [gender, semantic_plan.get("core_product", "")] if part).strip(),
            *[
                " ".join(part for part in [gender, alias] if part).strip()
                for alias in semantic_plan.get("product_aliases", [])[:4]
            ],
            " ".join(
                part
                for part in [gender, semantic_plan.get("core_product", ""), *semantic_plan.get("must_have_terms", [])[:2]]
                if part
            ).strip(),
            " ".join(
                part
                for part in [gender, semantic_plan.get("core_product", ""), *semantic_plan.get("soft_terms", [])[:1]]
                if part
            ).strip(),
            core_query,
            product_phrase,
            " ".join(part for part in [gender, " ".join(product_tokens[:5])] if part).strip()
            if product_tokens and " ".join(product_tokens) != product_phrase
            else "",
            " ".join(part for part in [gender, product_phrase] if part).strip(),
            " ".join([core_query, *search_discriminators[:1]]).strip() if core_query and search_discriminators else "",
            " ".join([core_query, *search_discriminators[:2]]).strip() if core_query and len(search_discriminators) >= 2 else "",
            strict_query if non_variant_attributes else "",
            " ".join([core_query, task_context["color"]]).strip()
            if core_query and task_context.get("color") and self._is_search_friendly_term(task_context["color"])
            else "",
            strict_query
            if (search_discriminators and not non_variant_attributes) or self._query_graph_example_support(strict_query) >= 0.55
            else "",
            " ".join(part for part in [gender, task_context.get("task_type", "").replace("_", " ")] if part).strip()
            if not product_phrase
            else "",
        ]
        for query in query_sources:
            self._append_query(queries, query)
        for query in self._variant_search_queries(task_context, task_description, include_size=False):
            self._append_query(queries, query)

        return queries or [canonicalize_action_string(task_description)]

    def _llm_catalog_query_choice(
        self,
        task_description: str,
        task_context: Optional[Dict] = None,
        plan_state: Optional[Dict] = None,
    ) -> str:
        task_context = task_context or parse_webshop_goal(task_description)
        plan_state = plan_state or {}
        catalog_hints = self._catalog_title_hints(task_context, task_description, limit=6)
        if not catalog_hints:
            return ""
        if plan_state.get("llm_calls", 0) >= self.max_llm_calls_per_episode:
            return ""
        prompt = self._build_webshop_catalog_query_choice_prompt(
            task_description=task_description,
            task_context=task_context,
            catalog_hints=catalog_hints,
        )
        response = self.llm.chat([{"role": "user", "content": prompt}], temperature=0.0, max_tokens=48).strip()
        plan_state["llm_calls"] = plan_state.get("llm_calls", 0) + 1
        query = self._normalize_search_query(response)
        if not query or query == "none":
            return ""
        if self._search_query_compatibility(task_context, task_description, query) < 0.05:
            return ""
        return query

    @staticmethod
    def _extract_json_payload(text: str) -> Dict:
        text = (text or "").strip()
        if not text:
            return {}
        try:
            return json.loads(text)
        except Exception:
            pass
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            return {}
        try:
            return json.loads(match.group(0))
        except Exception:
            return {}

    @staticmethod
    def _canonicalize_string_list(items, limit: int = 6) -> List[str]:
        outputs = []
        for item in items or []:
            normalized = canonicalize_action_string(str(item))
            if normalized:
                outputs.append(normalized)
        return outputs[:limit]

    def _llm_semantic_plan(
        self,
        task_description: str,
        task_context: Dict[str, str],
        plan_state: Dict,
    ) -> Dict:
        if plan_state.get("semantic_plan"):
            return plan_state["semantic_plan"]
        if plan_state.get("llm_calls", 0) >= self.max_llm_calls_per_episode:
            return {}
        prompt = self._build_webshop_semantic_plan_prompt(
            task_description=task_description,
            task_context=task_context,
        )
        response = self.llm.chat([{"role": "user", "content": prompt}], temperature=0.0, max_tokens=220)
        plan_state["llm_calls"] = plan_state.get("llm_calls", 0) + 1
        payload = self._extract_json_payload(response)
        if not isinstance(payload, dict):
            payload = {}
        semantic_plan = {
            "core_product": canonicalize_action_string(str(payload.get("core_product", ""))),
            "product_aliases": self._canonicalize_string_list(payload.get("product_aliases", []), limit=6),
            "must_have_terms": self._canonicalize_string_list(payload.get("must_have_terms", []), limit=6),
            "soft_terms": self._canonicalize_string_list(payload.get("soft_terms", []), limit=6),
            "avoid_terms": self._canonicalize_string_list(payload.get("avoid_terms", []), limit=6),
            "variant_constraints": payload.get("variant_constraints", {}) or {},
            "buy_requirements": self._canonicalize_string_list(payload.get("buy_requirements", []), limit=6),
        }
        fallback_core_product = self._extract_core_product_query(task_context, task_description)
        if not semantic_plan["core_product"] or self._search_query_compatibility(task_context, task_description, semantic_plan["core_product"]) < 0.12:
            semantic_plan["core_product"] = fallback_core_product
        semantic_plan["product_aliases"] = [
            item
            for item in semantic_plan["product_aliases"]
            if self._search_query_compatibility(task_context, task_description, item) >= 0.08
        ][:6]
        semantic_plan["must_have_terms"] = [
            item
            for item in semantic_plan["must_have_terms"]
            if self._search_query_compatibility(task_context, task_description, item) >= -0.05
        ][:6]
        semantic_plan["soft_terms"] = [
            item
            for item in semantic_plan["soft_terms"]
            if self._search_query_compatibility(task_context, task_description, item) >= -0.05
        ][:6]
        if semantic_plan["core_product"] and semantic_plan["core_product"] not in semantic_plan["product_aliases"]:
            semantic_plan["product_aliases"].insert(0, semantic_plan["core_product"])
        plan_state["semantic_plan"] = semantic_plan
        return semantic_plan

    def _fallback_semantic_plan(self, task_description: str, task_context: Dict[str, str], plan_state: Dict) -> Dict:
        if plan_state.get("semantic_plan"):
            return plan_state["semantic_plan"]
        core_product = self._extract_core_product_query(task_context, task_description)
        resolved_phrase = self._resolved_product_phrase(task_context, task_description)
        aliases = []
        for value in [core_product, resolved_phrase, task_context.get("product_phrase", "")]:
            normalized = canonicalize_action_string(value)
            if normalized and normalized not in aliases:
                aliases.append(normalized)
        semantic_plan = {
            "core_product": core_product,
            "product_aliases": aliases[:6],
            "must_have_terms": self._search_discriminators(task_context),
            "soft_terms": [],
            "avoid_terms": [],
            "variant_constraints": {
                "size": task_context.get("size", ""),
                "color": task_context.get("color", ""),
            },
            "buy_requirements": self._search_discriminators(task_context),
        }
        plan_state["semantic_plan"] = semantic_plan
        return semantic_plan

    def _ensure_webshop_semantic_plan(self, task_description: str, task_context: Dict[str, str], plan_state: Dict) -> Dict:
        if plan_state.get("semantic_plan"):
            return plan_state["semantic_plan"]
        should_use_llm = bool(
            plan_state.get("pending_search_rewrite")
            or int(plan_state.get("query_attempt", 0) or 0) >= 3
            or self._webshop_recent_stuck(plan_state)
        ) and plan_state.get("llm_calls", 0) < self.max_llm_calls_per_episode
        if should_use_llm:
            semantic_plan = self._llm_semantic_plan(task_description, task_context, plan_state)
            if semantic_plan:
                return semantic_plan
        return self._fallback_semantic_plan(task_description, task_context, plan_state)

    def _llm_search_queries(self, task_description: str, task_context: Optional[Dict] = None, plan_state: Optional[Dict] = None) -> List[str]:
        task_context = task_context or parse_webshop_goal(task_description)
        plan_state = plan_state or {}
        semantic_plan = plan_state.get("semantic_plan", {})
        catalog_hints = self._catalog_title_hints(task_context, task_description)
        prompt = self._build_webshop_search_queries_prompt(
            task_description=task_description,
            task_context=task_context,
            plan_state=plan_state,
            catalog_hints=catalog_hints,
            semantic_plan=semantic_plan,
        )
        response = self.llm.chat([{"role": "user", "content": prompt}], temperature=0.0, max_tokens=80)
        plan_state["llm_calls"] = plan_state.get("llm_calls", 0) + 1
        queries = []
        for line in response.splitlines():
            line = canonicalize_action_string(line)
            if line and line not in {"none", "null"} and line not in queries:
                queries.append(line)
        return queries

    @staticmethod
    def _variant_targets(task_context: Dict[str, str]) -> List[Tuple[str, str]]:
        ordered = []
        for key in ("size", "color"):
            value = task_context.get(key, "")
            if value:
                ordered.append((key, value))
        return ordered

    def _required_option_targets(self, task_context: Dict[str, str], clickables: List[str]) -> List[Tuple[str, str]]:
        ordered = list(self._variant_targets(task_context))
        seen = {_normalize_webshop_option(value) for _, value in ordered if _normalize_webshop_option(value)}
        for key, value in (task_context.get("attribute_constraints", {}) or {}).items():
            if key in {"size", "color"}:
                continue
            value = str(value or "").strip()
            normalized = _normalize_webshop_option(value)
            if not normalized or normalized in seen:
                continue
            if self._match_clickable_exact(clickables, value):
                ordered.append((key, value))
                seen.add(normalized)
        return ordered

    @staticmethod
    def _missing_catalog_supported_options(
        task_context: Dict[str, str],
        selected_options: set[str],
        plan_state: Dict,
    ) -> List[str]:
        option_values_by_key = plan_state.get("last_result_candidate_option_values", {}) or {}
        missing = []
        for key, value in (task_context.get("attribute_constraints", {}) or {}).items():
            if key in {"size", "color"}:
                continue
            value_norm = _normalize_webshop_option(str(value))
            if not value_norm:
                continue
            candidates = option_values_by_key.get(canonicalize_action_string(key), [])
            if not candidates:
                continue
            has_target_option = any(_webshop_option_exact_match(candidate, value_norm) for candidate in candidates)
            if not has_target_option:
                continue
            if not any(WebshopSkillGraphAgent._selected_option_matches_target(selected, value) for selected in selected_options):
                missing.append(value_norm)
        return missing

    @staticmethod
    def _selected_option_matches_target(selected: str, target: str) -> bool:
        selected_norm = _normalize_webshop_option(selected)
        target_norm = _normalize_webshop_option(target)
        if _webshop_option_exact_match(selected_norm, target_norm):
            return True
        if not selected_norm or not target_norm:
            return False
        selected_tokens = set(selected_norm.split())
        target_tokens = set(target_norm.split())
        if target_tokens and target_tokens <= selected_tokens:
            selected_has_number = bool(re.search(r"\d", selected_norm))
            target_has_number = bool(re.search(r"\d", target_norm))
            return selected_has_number == target_has_number
        return False

    def _unsatisfied_required_targets(
        self,
        task_context: Dict[str, str],
        clickables: List[str],
        selected_options: set[str],
    ) -> List[Tuple[str, str]]:
        return [
            (key, target)
            for key, target in self._required_option_targets(task_context, clickables)
            if not any(self._selected_option_matches_target(selected, target) for selected in selected_options)
        ]

    def _all_required_options_satisfied(
        self,
        task_context: Dict[str, str],
        clickables: List[str],
        selected_options: set[str],
    ) -> bool:
        return not self._unsatisfied_required_targets(task_context, clickables, selected_options)

    @staticmethod
    def _set_webshop_rewrite_query(plan_state: Dict, query: str = "") -> None:
        if query:
            plan_state["llm_query"] = query
        plan_state["pending_search_rewrite"] = False

    @staticmethod
    def _merge_queries(primary: List[str], plan_state: Dict) -> List[str]:
        queries = list(primary)
        for query in list(plan_state.get("llm_queries", []) or []) + [plan_state.get("llm_query", "")]:
            if query and query not in queries:
                queries.append(query)
        return queries

    def _choose_webshop_search_action(
        self,
        task_description: str,
        task_context: Dict[str, str],
        observation: str,
        clickables: List[str],
        plan_state: Dict,
        queries: List[str],
        query_attempt: int,
    ) -> Dict:
        candidate_actions = self._graph_search_candidates(task_context, task_description, plan_state)
        if candidate_actions:
            selected_action = self._select_webshop_candidate(
                task_description,
                task_context,
                observation,
                candidate_actions,
                plan_state,
                stage="search",
                clickables=clickables,
            )
            if selected_action:
                return self._webshop_action_payload(selected_action, observation, plan_state, default_type="graph_search")

        preferred_query = self._preferred_initial_search_query(task_description, task_context, plan_state)
        if preferred_query and preferred_query not in queries:
            queries.insert(0, preferred_query)
        query = queries[min(query_attempt, len(queries) - 1)] if queries else canonicalize_action_string(task_description)
        search_candidates = [f"search[{candidate_query}]" for candidate_query in queries[:6] if candidate_query]
        selected_action = self._select_webshop_candidate(
            task_description,
            task_context,
            observation,
            search_candidates or [f"search[{query}]"],
            plan_state,
            stage="search",
            clickables=clickables,
        )
        return self._webshop_action_payload(selected_action or f"search[{query}]", observation, plan_state, default_type="graph_search")

    def _choose_webshop_result_action(
        self,
        task_description: str,
        task_context: Dict[str, str],
        observation: str,
        clickables: List[str],
        plan_state: Dict,
        queries: List[str],
        total_results: int,
        page_info: Dict[str, int],
        query_attempt: int,
        semantic_plan: Dict,
    ) -> Optional[Dict]:
        if total_results > 0:
            visited_products = set(plan_state.get("visited_products", []))
            ranked_candidates = self._rank_result_candidates(
                task_context,
                task_description,
                observation,
                visited_products,
                semantic_plan=semantic_plan,
            )
            rewrite_query = self._result_page_requires_rewrite(
                task_context,
                task_description,
                ranked_candidates,
                total_results,
                query_attempt,
                len(queries),
                plan_state,
            )
            if rewrite_query is not None and self.BACK_TARGET in clickables:
                if rewrite_query:
                    self._set_webshop_rewrite_query(plan_state, rewrite_query)
                return self._webshop_simple_action(self.BACK_ACTION, "graph_refine_search")

            result_candidates = self._graph_result_candidates(
                task_context,
                task_description,
                observation,
                clickables,
                visited_products,
                query_attempt,
                len(queries),
                plan_state,
            )
            if total_results <= 2 and not visited_products:
                product_candidates = [action for action in result_candidates if _is_webshop_product_click(action)]
                if product_candidates:
                    result_candidates = product_candidates
            selected_action = self._select_webshop_candidate(
                task_description,
                task_context,
                observation,
                result_candidates,
                plan_state,
                stage="result",
                ranked_candidates=ranked_candidates,
                clickables=clickables,
            )
            if selected_action:
                return self._webshop_action_payload(
                    selected_action,
                    observation,
                    plan_state,
                    ranked_candidates=ranked_candidates,
                )

        followup_candidates = self._webshop_result_followup_action(
            total_results=total_results,
            page_info=page_info,
            clickables=clickables,
            query_attempt=query_attempt,
            query_count=len(queries),
        )
        selected_followup = self._select_webshop_candidate(
            task_description,
            task_context,
            observation,
            followup_candidates,
            plan_state,
            stage="result",
            clickables=clickables,
        )
        if selected_followup:
            decision_type = "graph_refine_search" if selected_followup == self.BACK_ACTION else "graph_next_page"
            return self._webshop_action_payload(selected_followup, observation, plan_state, default_type=decision_type)
        return None

    def _choose_webshop_detail_action(
        self,
        task_description: str,
        task_context: Dict[str, str],
        observation: str,
        available_actions: Dict,
        clickables: List[str],
        plan_state: Dict,
    ) -> Optional[Dict]:
        if self.BUY_TARGET not in clickables:
            return None
        selected_options = set(plan_state.get("selected_options", []))
        recent_actions = [action.lower() for action in plan_state.get("recent_actions", [])[-3:]]
        budget = self._budget_value(task_context)
        price_min, _ = self._detail_page_price_range(observation)
        combined_evidence = self._combined_evidence_text(observation, plan_state)
        detail_is_viable = self._detail_page_is_viable(task_context, task_description, combined_evidence)
        detail_is_soft_viable = self._detail_page_soft_viable(task_context, task_description, combined_evidence)
        missing_required = self._webshop_missing_required_variants(task_context, clickables, selected_options)
        catalog_missing = self._missing_catalog_supported_options(task_context, selected_options, plan_state)
        missing_required.extend(option for option in catalog_missing if option not in missing_required)

        required_actions = self._webshop_required_variant_actions(task_context, clickables, selected_options)
        detail_candidates = self._webshop_prepare_detail_candidates(
            detail_candidates=self._graph_detail_candidates(task_context, observation, available_actions, plan_state),
            clickables=clickables,
            allow_buy_path=not missing_required,
            force_back=(not detail_is_viable and not detail_is_soft_viable) or self._price_hard_mismatch(price_min, budget),
        )
        fresh_required = [
            action
            for action in required_actions
            if [recent.lower() for recent in plan_state.get("recent_actions", [])[-4:]].count(action.lower()) == 0
        ]
        candidate_actions = self._dedupe_actions(fresh_required + required_actions + detail_candidates)
        buy_allowed = (
            not missing_required
            and not self._price_hard_mismatch(price_min, budget)
            and self._passes_buy_gate(task_context, observation, plan_state)
        )
        if buy_allowed and self.BUY_ACTION not in candidate_actions:
            candidate_actions.append(self.BUY_ACTION)
        if (
            buy_allowed
            and len(recent_actions) >= 2
            and recent_actions[-1] == recent_actions[-2]
            and recent_actions[-1].startswith("click[")
            and self._recent_variant_satisfied(task_context, plan_state)
        ):
            candidate_actions.append(self.BUY_ACTION)
        if missing_required and self.BACK_TARGET in clickables:
            candidate_actions.append(self.BACK_ACTION)
        selected_action = self._select_webshop_candidate(
            task_description,
            task_context,
            observation,
            candidate_actions,
            plan_state,
            stage="detail",
            clickables=clickables,
            use_llm_when_ambiguous=True,
        )
        if selected_action:
            return self._webshop_action_payload(selected_action, observation, plan_state, default_type="graph_detail")
        return None

    def _choose_webshop_fallback_action(
        self,
        task_description: str,
        task_context: Dict[str, str],
        observation: str,
        clickables: List[str],
        page_info: Dict[str, int],
        plan_state: Dict,
    ) -> Dict:
        fallback_action = self._select_webshop_candidate(
            task_description,
            task_context,
            observation,
            self._fallback_navigation_candidates(clickables, page_info, plan_state),
            plan_state,
            stage="fallback",
            clickables=clickables,
            use_llm_when_ambiguous=False,
        )
        if fallback_action:
            return self._webshop_action_payload(fallback_action, observation, plan_state, default_type="graph_fallback")
        return self._webshop_simple_action(f"click[{clickables[0]}]" if clickables else "search[]", "hard_fallback")

    def choose_action(self, task_description: str, observation: str, available_actions: Dict, plan_state: Dict) -> Dict:
        self._refresh_skill_plan_if_needed(task_description, observation, plan_state)
        task_context = parse_webshop_goal(task_description)
        clickables = [click.lower() for click in available_actions.get("clickables", [])]
        query_attempt = int(plan_state.get("query_attempt", 0))
        graph_stage_action = self._graph_stage_action(task_description, task_context, observation, available_actions, plan_state)
        if graph_stage_action:
            return graph_stage_action

        semantic_plan = self._ensure_webshop_semantic_plan(task_description, task_context, plan_state)
        queries = self._merge_queries(self._build_search_queries(task_context, task_description, semantic_plan=semantic_plan), plan_state)
        if available_actions.get("has_search_bar", False):
            return self._choose_webshop_search_action(
                task_description,
                task_context,
                observation,
                clickables,
                plan_state,
                queries,
                query_attempt,
            )

        total_results = self._extract_total_results(observation)
        page_info = self._extract_page_info(observation)
        if total_results == 0:
            refine_action = self._webshop_zero_result_refine_action(
                task_description=task_description,
                task_context=task_context,
                observation=observation,
                available_actions=available_actions,
                plan_state=plan_state,
                query_attempt=query_attempt,
                queries=queries,
            )
            if refine_action is not None:
                return refine_action

        result_action = self._choose_webshop_result_action(
            task_description,
            task_context,
            observation,
            clickables,
            plan_state,
            queries,
            total_results,
            page_info,
            query_attempt,
            semantic_plan,
        )
        if result_action:
            return result_action

        detail_action = self._choose_webshop_detail_action(
            task_description,
            task_context,
            observation,
            available_actions,
            clickables,
            plan_state,
        )
        if detail_action:
            return detail_action

        return self._choose_webshop_fallback_action(task_description, task_context, observation, clickables, page_info, plan_state)

class ScienceWorldSkillGraphAgent(GroundedActionMixin):
    ROOMS = [
        "kitchen",
        "foundry",
        "workshop",
        "bathroom",
        "outside",
        "living room",
        "bedroom",
        "greenhouse",
        "art studio",
        "hallway",
    ]

    def __init__(
        self,
        graph: nx.DiGraph,
        llm: OpenAILLM,
        top_k_skills: int = 6,
        max_llm_calls_per_episode: int = 2,
        use_graph_edges: bool = True,
    ):
        self.graph = graph
        self.llm = llm
        self.top_k_skills = top_k_skills
        self.max_llm_calls_per_episode = max_llm_calls_per_episode
        self.use_graph_edges = use_graph_edges

    @staticmethod
    def _scienceworld_simple_action(action: str, decision_type: str) -> Dict:
        return {"action": action, "decision_type": decision_type, "candidate": None}

    @staticmethod
    def _scienceworld_candidate_text(candidate_actions: List[str]) -> str:
        return "\n".join(f"- {action}" for action in candidate_actions[:16]) if candidate_actions else "- look around"

    @staticmethod
    def _build_scienceworld_system_prompt() -> str:
        rooms = "\n".join(f"- {room}" for room in ScienceWorldSkillGraphAgent.ROOMS)
        action_patterns = "\n".join(
            f"- {pattern}"
            for pattern in [
                "teleport to ROOM",
                "look around",
                "examine OBJECT",
                "look at OBJECT",
                "read OBJECT",
                "focus on OBJECT",
                "pick up OBJECT",
                "move OBJECT to OBJECT",
                "open OBJECT",
                "close OBJECT",
                "activate OBJECT",
                "deactivate OBJECT",
                "connect OBJECT to OBJECT",
                "disconnect OBJECT",
                "use OBJECT",
                "use OBJECT on OBJECT",
                "pour OBJECT into OBJECT",
                "mix OBJECT",
                "wait",
                "wait1",
            ]
        )
        return (
            "You are selecting the next AtomicOp or direct action for HiSkill execution in ScienceWorld.\n"
            "Use exact ScienceWorld commands only.\n\n"
            "Rooms in ScienceWorld:\n"
            f"{rooms}\n\n"
            "Valid action patterns include:\n"
            f"{action_patterns}\n\n"
            "HiSkill selection rules:\n"
            "- In the default case, follow the first pending AtomicOp of the active skill.\n"
            "- If prerequisites are missing, use a support action surfaced from supports edges.\n"
            "- If execution is stuck or repeatedly fails, use a recovery action surfaced from recovers_with edges.\n"
            "- If no graph-supported action is suitable, choose a direct fallback action from the candidate list.\n"
            "- Do not create new AtomicOp nodes; choose one concrete action from the provided candidates.\n\n"
            "Important constraints:\n"
            "- Use simple environment object names, not long natural-language paraphrases.\n"
            "- If a container is closed, open it before trying to use or move contents.\n"
            "- If the environment returns an ambiguity menu, the next action should be only the integer index.\n"
            "- Prefer actions grounded in the current observation and candidate list; do not invent unsupported actions.\n"
            "- If the task gives a target object type instead of a specific object, infer the best visible object from the observation.\n"
            "- Avoid repeating actions that produced no new observation or score progress.\n\n"
            "Return exactly:\n"
            "Thought: <brief reasoning>\n"
            "Action: <one valid ScienceWorld action>\n"
        )

    @staticmethod
    def _build_scienceworld_decision_prompt(
        task_description: str,
        task_context: Dict,
        guidance: str,
        state_summary: str,
        recent_actions: List[str],
        observation: str,
        candidate_actions: List[str],
    ) -> str:
        return (
            f"{ScienceWorldSkillGraphAgent._build_scienceworld_system_prompt()}\n"
            f"Task:\n{task_description}\n\n"
            f"Task context:\n{json.dumps(task_context, ensure_ascii=False)}\n\n"
            f"Active skill and retrieved subgraph guidance:\n{guidance}\n\n"
            f"Task state:\n{state_summary}\n\n"
            f"Recent actions:\n{(' -> '.join(recent_actions) if recent_actions else 'none')}\n\n"
            f"Current observation:\n{observation}\n\n"
            "Candidate actions grounded from pending AtomicOps, support/recovery edges, or direct fallback:\n"
            f"{ScienceWorldSkillGraphAgent._scienceworld_candidate_text(candidate_actions)}\n\n"
            "Choose exactly one action from the candidate list. The list is ordered by HiSkill grounding priority; "
            "prefer the earliest action that is executable and advances the task unless the task state or current observation proves it is wrong."
        )

    @staticmethod
    def _parse_llm_action(response: str) -> str:
        _, action = ScienceWorldSkillGraphAgent._parse_thought_action(response)
        return action or "look around"

    @staticmethod
    def _parse_thought_action(response: str) -> Tuple[str, str]:
        thought = ""
        action = ""
        for line in response.splitlines():
            stripped = line.strip()
            if stripped.lower().startswith("thought:"):
                thought = stripped.split(":", 1)[1].strip()
            elif stripped.lower().startswith("action:"):
                action = stripped.split(":", 1)[1].strip()
        if not action and response.strip():
            action = response.strip().splitlines()[-1].strip()
        return thought, action

    @staticmethod
    def _extract_measured_temperature(observation: str) -> Optional[float]:
        match = re.search(r"temperature of\s+(-?[0-9]+(?:\.[0-9]+)?)\s+degrees celsius", observation, re.IGNORECASE)
        return float(match.group(1)) if match else None

    @staticmethod
    def _extract_focused_target_from_observation(observation: str) -> str:
        match = re.search(r"You focus on the ([a-z0-9 _\-]+)\.", observation, re.IGNORECASE)
        return match.group(1).lower().strip() if match else ""

    @staticmethod
    def _extract_picked_object_from_observation(observation: str) -> str:
        match = re.search(r"You move the ([a-z0-9 _\-]+) to the inventory\.", observation, re.IGNORECASE)
        return match.group(1).lower().strip() if match else ""

    @staticmethod
    def extract_current_room(observation: str) -> str:
        lower = observation.lower()
        for room in ScienceWorldSkillGraphAgent.ROOMS:
            if f"this room is called the {room}" in lower or f"this outside location is called the {room}" in lower:
                return room
        return ""

    @staticmethod
    def sanitize_action(action: str) -> str:
        action = (action or "").strip().strip("`").strip()
        lower = action.lower()
        if not lower:
            return ""
        if re.fullmatch(r"\d+", lower):
            return lower
        lower = lower.replace("_", " ").replace("|", " ").strip()
        lower = re.sub(r"\s+", " ", lower)

        if lower in {"look", "look around", "lookaround", "look around."}:
            return "look around"
        if lower in {"wait", "wait1"}:
            return "wait1"
        for prefix in ["go to ", "go room ", "go to room ", "goto ", "teleport "]:
            if not lower.startswith(prefix):
                continue
            destination = lower[len(prefix):].strip()
            if destination.startswith("to "):
                destination = destination[3:].strip()
            if destination in ScienceWorldSkillGraphAgent.ROOMS:
                return f"teleport to {destination}"
        if lower.startswith("take "):
            return f"pick up {lower[len('take '):].strip()}"
        if lower.startswith("pick up "):
            return lower
        if lower.startswith("focus on "):
            return lower
        if lower.startswith("move ") and " to " in lower:
            return lower
        if lower.startswith("use "):
            return lower
        if lower.startswith("examine "):
            return lower
        if lower.startswith("look at "):
            return lower
        if lower.startswith("read "):
            return lower
        if lower.startswith("open "):
            return lower
        if lower.startswith("close "):
            return lower
        if lower.startswith("activate "):
            return lower
        if lower.startswith("deactivate "):
            return lower
        if lower.startswith("connect ") and " to " in lower:
            return lower
        if lower.startswith("disconnect "):
            return lower
        if lower.startswith("pour ") and " into " in lower:
            return lower
        if lower.startswith("mix "):
            return lower
        return lower

    @staticmethod
    def _is_component_object(name: str) -> bool:
        lowered = (name or "").lower()
        return any(token in lowered for token in ["battery", "wire", "light bulb", "thermometer"])

    @classmethod
    def initialize_plan_state(cls, plan: Dict, task_context: Dict, observation: str, valid_actions: List[str]) -> Dict:
        return {
            "plan": plan["plan"],
            "selected_skill_ids": plan.get("selected_skill_ids", []),
            "retrieved_skill_ids": plan.get("retrieved_skills", []),
            "retrieved_atomic_ops": plan.get("retrieved_atomic_ops", []),
            "subgraph_node_ids": plan.get("subgraph_node_ids", []),
            "subgraph_edges": plan.get("subgraph_edges", []),
            "task_context": task_context,
            "recent_actions": [],
            "recent_decisions": [],
            "recent_observations": [observation],
            "llm_calls": 0,
            "current_room": cls.extract_current_room(observation),
            "looked_in_room": False,
            "searched_rooms": [],
            "inventory_objects": [],
            "valid_actions": valid_actions,
            "cursor": 0,
            "step_count": 0,
            "best_score": 0.0,
            "focused_target": "",
            "carried_target": "",
            "blocked_actions": [],
            "action_progress": {},
            "placed_targets": [],
        }

    @classmethod
    def update_plan_state(
        cls,
        plan_state: Dict,
        task_context: Dict,
        action: str,
        decision_type: str,
        next_observation: str,
        valid_actions: List[str],
        best_score: float,
        advance_to_cursor: Optional[int] = None,
    ) -> None:
        plan_state["best_score"] = best_score
        plan_state["recent_actions"].append(action)
        plan_state["recent_actions"] = plan_state["recent_actions"][-8:]
        plan_state["recent_decisions"].append(decision_type)
        plan_state["recent_decisions"] = plan_state["recent_decisions"][-8:]
        plan_state["recent_observations"].append(next_observation)
        plan_state["recent_observations"] = plan_state["recent_observations"][-8:]
        plan_state["step_count"] = int(plan_state.get("step_count", 0)) + 1
        plan_state["valid_actions"] = valid_actions
        action_key = cls.sanitize_action(action)
        action_progress = dict(plan_state.get("action_progress", {}))
        previous_best = float(plan_state.get("_previous_best_score", 0.0) or 0.0)
        current_best = float(best_score or 0.0)
        progressed = current_best > previous_best
        record = action_progress.get(action_key, {"count": 0, "no_progress": 0})
        record["count"] = int(record.get("count", 0)) + 1
        record["no_progress"] = 0 if progressed else int(record.get("no_progress", 0)) + 1
        action_progress[action_key] = record
        plan_state["action_progress"] = action_progress
        plan_state["_previous_best_score"] = current_best
        invalid_feedback = any(
            marker in next_observation.lower()
            for marker in [
                "no known action matches",
                "i don't understand",
                "that's not a valid action",
                "you can't",
            ]
        )
        blocked_actions = set(plan_state.get("blocked_actions", []))
        if invalid_feedback or (
            record["no_progress"] >= 1
            and not action_key.startswith("teleport to ")
            and action_key not in {"look around", "wait", "wait1"}
        ):
            blocked_actions.add(action_key)
        plan_state["blocked_actions"] = sorted(blocked_actions)[-64:]
        if advance_to_cursor is not None:
            plan_state["cursor"] = max(int(plan_state.get("cursor", 0)), int(advance_to_cursor))

        next_room = cls.extract_current_room(next_observation)
        if next_room and next_room != plan_state.get("current_room"):
            plan_state["current_room"] = next_room
            plan_state["looked_in_room"] = False
            if next_room not in plan_state.get("searched_rooms", []):
                plan_state["searched_rooms"].append(next_room)
        if action == "look around":
            plan_state["looked_in_room"] = True
        if action.startswith("teleport to "):
            room = action[len("teleport to "):].strip()
            if room and room not in plan_state.get("searched_rooms", []):
                plan_state["searched_rooms"].append(room)
            plan_state["current_room"] = room
            plan_state["looked_in_room"] = False
        if action.startswith("focus on "):
            plan_state["focused_target"] = action[len("focus on "):].strip().lower()

        if action.startswith("pick up "):
            picked_name = action[len("pick up "):].strip().lower()
            inventory_objects = set(plan_state.get("inventory_objects", []))
            inventory_objects.add(picked_name)
            plan_state["inventory_objects"] = sorted(inventory_objects)
            target_keys = {
                str(task_context.get("target_object", "")).lower(),
                str(task_context.get("target_seed", "")).lower(),
            }
            if picked_name in target_keys or (not cls._is_component_object(picked_name) and not plan_state.get("carried_target")):
                plan_state["carried_target"] = picked_name
            if "thermometer" in picked_name:
                plan_state["has_thermometer"] = True
            if picked_name == "battery":
                plan_state["has_battery"] = True
            if "wire" in picked_name:
                if not plan_state.get("has_wire_a"):
                    plan_state["has_wire_a"] = True
                elif not plan_state.get("has_wire_b"):
                    plan_state["has_wire_b"] = True
            if "light bulb" in picked_name:
                plan_state["has_bulb"] = True

        if action.startswith("move "):
            move_target = action[len("move "):].split(" to ", 1)[0].strip().lower() if " to " in action else ""
            carried_target = canonicalize_action_string(plan_state.get("carried_target", ""))
            normalized_move_target = re.sub(r"\s+in inventory$", "", move_target).strip()
            if move_target and (
                move_target == plan_state.get("carried_target", "")
                or (carried_target and (carried_target in normalized_move_target or normalized_move_target in carried_target))
            ):
                plan_state["carried_target"] = ""
            inventory_objects = [
                item
                for item in plan_state.get("inventory_objects", [])
                if not (
                    item == move_target
                    or item == normalized_move_target
                    or (canonicalize_action_string(item) and canonicalize_action_string(item) in canonicalize_action_string(normalized_move_target))
                    or (canonicalize_action_string(normalized_move_target) and canonicalize_action_string(normalized_move_target) in canonicalize_action_string(item))
                )
            ]
            plan_state["inventory_objects"] = inventory_objects
            destination = action.split(" to ", 1)[1].strip().lower() if " to " in action else ""
            target_keys = {
                canonicalize_action_string(str(task_context.get("target_object", ""))),
                canonicalize_action_string(str(task_context.get("target_seed", ""))),
                canonicalize_action_string(plan_state.get("focused_target", "")),
            }
            normalized_target = canonicalize_action_string(move_target)
            if normalized_target and any(key and (key in normalized_target or normalized_target in key) for key in target_keys):
                placed_targets = set(plan_state.get("placed_targets", []))
                placed_targets.add(normalized_target)
                if destination:
                    placed_targets.add(canonicalize_action_string(destination))
                plan_state["placed_targets"] = sorted(placed_targets)

        focused_from_obs = cls._extract_focused_target_from_observation(next_observation)
        if focused_from_obs:
            current_focus = canonicalize_action_string(plan_state.get("focused_target", ""))
            observed_focus = canonicalize_action_string(focused_from_obs)
            if not current_focus or len(observed_focus.split()) >= len(current_focus.split()):
                plan_state["focused_target"] = focused_from_obs
        picked_from_obs = cls._extract_picked_object_from_observation(next_observation)
        if picked_from_obs:
            inventory_objects = set(plan_state.get("inventory_objects", []))
            inventory_objects.add(picked_from_obs)
            plan_state["inventory_objects"] = sorted(inventory_objects)
            target_keys = {
                str(task_context.get("target_object", "")).lower(),
                str(task_context.get("target_seed", "")).lower(),
            }
            if picked_from_obs in target_keys or (not cls._is_component_object(picked_from_obs) and not plan_state.get("carried_target")):
                plan_state["carried_target"] = picked_from_obs
            if "thermometer" in picked_from_obs:
                plan_state["has_thermometer"] = True
            if picked_from_obs == "battery":
                plan_state["has_battery"] = True
            if "wire" in picked_from_obs:
                if not plan_state.get("has_wire_a"):
                    plan_state["has_wire_a"] = True
                elif not plan_state.get("has_wire_b"):
                    plan_state["has_wire_b"] = True
            if "light bulb" in picked_from_obs:
                plan_state["has_bulb"] = True
        measured_temp = cls._extract_measured_temperature(next_observation)
        if measured_temp is not None:
            plan_state["measured_temperature"] = measured_temp

    @staticmethod
    def _scienceworld_state_summary(task_context: Dict, plan_state: Dict, observation: str) -> str:
        lines = [
            f"room={plan_state.get('current_room', '') or 'unknown'}",
            f"looked_in_room={bool(plan_state.get('looked_in_room', False))}",
            f"focused_target={plan_state.get('focused_target', '') or 'none'}",
            f"carried_target={plan_state.get('carried_target', '') or 'none'}",
            f"inventory={', '.join(plan_state.get('inventory_objects', [])[:8]) or 'empty'}",
            f"best_score={plan_state.get('best_score', 0.0)}",
            f"step_count={plan_state.get('step_count', 0)}",
        ]
        if task_context.get("target_object"):
            lines.append(f"target_object={task_context['target_object']}")
        if task_context.get("target_object_type"):
            lines.append(f"target_object_type={task_context['target_object_type']}")
        if task_context.get("target_room"):
            lines.append(f"target_room={task_context['target_room']}")
        if task_context.get("target_container"):
            lines.append(f"target_container={task_context['target_container']}")
        if task_context.get("measurement_device"):
            lines.append(f"measurement_device={task_context['measurement_device']}")
        lines.append(f"observation_excerpt={observation[:240].replace(chr(10), ' ')}")
        return "\n".join(lines)

    def plan(self, task_description: str, current_observation: str = "") -> Dict:
        retrieved = retrieve_relevant_nodes_scienceworld(
            self.graph,
            task_description,
            current_observation=current_observation,
            top_k_skills=self.top_k_skills,
            use_graph_edges=self.use_graph_edges,
            embedding_client=self.llm,
        )
        skills = retrieved.get("skills", [])
        plan_items = [{"type": "skill", "id": skill["node_id"], "reason": "scienceworld_rank"} for skill in skills[:3]]
        return {
            "task_type": retrieved["task_type"],
            "task_subtype": retrieved.get("task_subtype", ""),
            "task_context": retrieved["task_context"],
            "plan": plan_items,
            "selected_skill_ids": [item["id"] for item in plan_items],
            "retrieved_skills": [skill.get("node_id") for skill in skills],
            "retrieved_atomic_ops": [atomic.get("node_id") for atomic in retrieved.get("atomic_ops", [])],
            "subgraph_node_ids": retrieved.get("subgraph_node_ids", []),
            "subgraph_edges": retrieved.get("subgraph_edges", []),
        }

    def flush_cache(self):
        if hasattr(self.llm, "flush_cache"):
            self.llm.flush_cache()

    def _format_skill_guidance(self, plan_state: Dict) -> str:
        lines = []
        for item in plan_state.get("plan", []):
            if item.get("type") != "skill":
                continue
            skill_id = item.get("id")
            if skill_id not in self.graph.nodes:
                continue
            skill = self.graph.nodes[skill_id]
            lines.append(f"- {skill.get('title') or skill.get('name', skill_id)}: {skill.get('description', '')}")
            actions = list(skill.get("action_examples", [])[:5] or [])
            for op_id in skill.get("core_ops", [])[:5]:
                if op_id in self.graph.nodes:
                    actions.append(self.graph.nodes[op_id].get("raw_action") or self.graph.nodes[op_id].get("normalized_action", ""))
            if actions:
                lines.append(f"  Example actions: {' | '.join(actions[:4])}")
            examples = skill.get("examples", [])[:2]
            if examples:
                lines.append(f"  Example tasks: {' | '.join(examples)}")
            failures = skill.get("failure_modes", [])[:2]
            if failures:
                lines.append(f"  Common failures: {' | '.join(failures)}")
        return "\n".join(lines) if lines else "No explicit scienceworld skills retrieved."

    @staticmethod
    def _valid_scienceworld_actions(plan_state: Dict) -> List[str]:
        return [action for action in plan_state.get("valid_actions", []) if isinstance(action, str) and action]

    @staticmethod
    def _scienceworld_action_blocked(plan_state: Dict, action: str) -> bool:
        action_key = ScienceWorldSkillGraphAgent.sanitize_action(action)
        if not action_key:
            return True
        if action_key in set(plan_state.get("blocked_actions", [])):
            return True
        recent = [ScienceWorldSkillGraphAgent.sanitize_action(item) for item in plan_state.get("recent_actions", [])[-5:]]
        if recent.count(action_key) >= 2:
            return True
        if action_key.startswith("teleport to "):
            target_room = action_key[len("teleport to "):].strip()
            current_room = canonicalize_action_string(plan_state.get("current_room", ""))
            if target_room and current_room == target_room:
                return True
        if action_key.startswith("focus on "):
            target = action_key[len("focus on "):].strip()
            focused = canonicalize_action_string(plan_state.get("focused_target", ""))
            if target and focused and (focused in target or target in focused) and not plan_state.get("placed_targets"):
                return True
        if action_key.startswith("pick up "):
            target = action_key[len("pick up "):].strip()
            held_values = {
                canonicalize_action_string(value)
                for value in plan_state.get("inventory_objects", []) + plan_state.get("placed_targets", [])
            }
            if any(value and (value in target or target in value) for value in held_values):
                return True
        if action_key.startswith("move ") and " to " in action_key and plan_state.get("placed_targets"):
            target = action_key[len("move "):].split(" to ", 1)[0].strip()
            placed_values = {canonicalize_action_string(value) for value in plan_state.get("placed_targets", [])}
            if any(value and (value in target or target in value) for value in placed_values):
                return True
        return False

    @staticmethod
    def _scienceworld_recent_penalty(plan_state: Dict, action: str) -> Tuple[int, int]:
        action_key = ScienceWorldSkillGraphAgent.sanitize_action(action)
        record = (plan_state.get("action_progress", {}) or {}).get(action_key, {})
        recent = [ScienceWorldSkillGraphAgent.sanitize_action(item) for item in plan_state.get("recent_actions", [])[-6:]]
        return int(record.get("no_progress", 0) or 0), recent.count(action_key)

    @staticmethod
    def _scienceworld_is_graph_action(action: str) -> bool:
        parsed = parse_scienceworld_action(action, task_context={})
        return parsed.action_type in {
            "look_around",
            "look_at",
            "examine",
            "read",
            "teleport",
            "pick_up",
            "focus",
            "move",
            "activate",
            "deactivate",
            "connect",
            "disconnect",
            "pour",
            "mix",
            "use",
            "wait",
            "wait1",
        }

    def _instantiate_scienceworld_atomic_op(self, atomic_node: Dict, task_context: Dict[str, str]) -> Dict:
        action_type = atomic_node.get("action_type", "unknown")
        args = {
            key: _resolve_placeholder(str(value), task_context)
            for key, value in (atomic_node.get("args", {}) or {}).items()
        }
        for key in ("object", "source"):
            value = canonicalize_action_string(args.get(key, ""))
            target = canonicalize_action_string(task_context.get("target_object", "") or task_context.get("target_seed", ""))
            object_type = canonicalize_action_string(task_context.get("target_object_type", ""))
            if target and value and not (value.startswith("{") and value.endswith("}")):
                if object_type and self._scienceworld_arg_matches_values([value], [object_type]):
                    args[key] = target
                elif task_context.get("target_seed") and "seed" in value.split():
                    args[key] = target
        if action_type == "look_around":
            text = "look around"
        elif action_type == "wait":
            text = "wait"
        elif action_type == "wait1":
            text = "wait1"
        elif action_type == "teleport":
            text = f"teleport to {args.get('room', '').strip()}"
        elif action_type == "pick_up":
            text = f"pick up {args.get('object', '').strip()}"
        elif action_type == "focus":
            text = f"focus on {args.get('object', '').strip()}"
        elif action_type == "move":
            text = f"move {args.get('object', '').strip()} to {args.get('destination', '').strip()}"
        elif action_type == "look_at":
            text = f"look at {args.get('object', '').strip()}"
        elif action_type == "examine":
            text = f"examine {args.get('object', '').strip()}"
        elif action_type == "read":
            text = f"read {args.get('object', '').strip()}"
        elif action_type == "open":
            text = f"open {args.get('object', '').strip()}"
        elif action_type == "close":
            text = f"close {args.get('object', '').strip()}"
        elif action_type == "activate":
            text = f"activate {args.get('object', '').strip()}"
        elif action_type == "deactivate":
            text = f"deactivate {args.get('object', '').strip()}"
        elif action_type == "disconnect":
            text = f"disconnect {args.get('object', '').strip()}"
        elif action_type == "connect":
            text = f"connect {args.get('source', '').strip()} to {args.get('target', '').strip()}"
        elif action_type == "pour":
            text = f"pour {args.get('source', '').strip()} into {args.get('destination', '').strip()}"
        elif action_type == "mix":
            text = f"mix {args.get('object', '').strip()}"
        elif action_type == "use":
            if args.get("target", "").strip():
                text = f"use {args.get('object', '').strip()} on {args.get('target', '').strip()}"
            else:
                text = f"use {args.get('object', '').strip()}"
        else:
            text = atomic_node.get("raw_action") or atomic_node.get("normalized_action", "look around")
        parsed = parse_scienceworld_action(text, task_context=task_context)
        parsed_args = dict(parsed.args or {})
        for key, value in args.items():
            normalized_value = canonicalize_action_string(str(value))
            if normalized_value and not (normalized_value.startswith("{") and normalized_value.endswith("}")):
                parsed_args[key] = normalized_value
        return {
            "text": text,
            "canonical": parsed.normalized_action,
            "action_type": parsed.action_type,
            "args": parsed_args,
        }

    def _adapt_scienceworld_atomic_to_state(self, desired_atomic: Dict, task_context: Dict[str, str], plan_state: Dict) -> Dict:
        if desired_atomic.get("action_type") != "teleport":
            return self._bind_scienceworld_atomic_to_state(desired_atomic, task_context, plan_state)
        already_grounded = bool(
            plan_state.get("inventory_objects")
            or canonicalize_action_string(plan_state.get("carried_target", ""))
            or canonicalize_action_string(plan_state.get("focused_target", ""))
        )
        target_room = task_context.get("source_room") or task_context.get("target_room")
        if already_grounded or not target_room:
            return desired_atomic
        adapted = dict(desired_atomic)
        adapted["args"] = dict(desired_atomic.get("args") or {}) | {"room": target_room}
        adapted["text"] = f"teleport to {target_room}"
        return adapted

    def _bind_scienceworld_atomic_to_state(self, desired_atomic: Dict, task_context: Dict[str, str], plan_state: Dict) -> Dict:
        if task_context.get("target_object") or task_context.get("target_seed"):
            return desired_atomic
        bound_target = canonicalize_action_string(plan_state.get("carried_target", "") or plan_state.get("focused_target", ""))
        if not bound_target:
            return desired_atomic
        action_type = desired_atomic.get("action_type", "")
        object_slots = {
            "focus": ("object",),
            "pick_up": ("object",),
            "look_at": ("object",),
            "examine": ("object",),
            "read": ("object",),
            "move": ("object",),
            "use": ("target",),
            "pour": ("source",),
        }.get(action_type, ())
        if not object_slots:
            return desired_atomic
        adapted = dict(desired_atomic)
        adapted_args = dict(desired_atomic.get("args") or {})
        graph_values = self._scienceworld_graph_arg_values(plan_state, {"object", "source", "target"})
        for slot in object_slots:
            raw_value = canonicalize_action_string(adapted_args.get(slot, ""))
            if not raw_value or raw_value.startswith("{") or self._scienceworld_arg_matches_values([raw_value], graph_values):
                adapted_args[slot] = bound_target
        adapted["args"] = adapted_args
        return adapted

    @staticmethod
    def _state_match_ratio(required_states: List[str], current_states: set[str]) -> float:
        required = [state for state in required_states if state]
        if not required:
            return 1.0
        return len(set(required) & current_states) / max(1, len(set(required)))

    def _scienceworld_state_features(self, task_context: Dict[str, str], plan_state: Dict) -> set[str]:
        features = set()
        current_room = canonicalize_action_string(plan_state.get("current_room", ""))
        if current_room:
            features.add("location_progress")
            features.add(f"room={current_room}")
        if not plan_state.get("looked_in_room", False):
            features.add("room_unscanned")
            features.add("navigation_needed")
        observation = canonicalize_action_string(" ".join(plan_state.get("recent_observations", [])[-1:]))
        target_candidates = [
            canonicalize_action_string(task_context.get("target_object", "")),
            canonicalize_action_string(task_context.get("target_seed", "")),
            canonicalize_action_string(task_context.get("target_container", "")),
            canonicalize_action_string(task_context.get("target_room", "")),
        ]
        target_candidates = [item for item in target_candidates if item]
        if any(target in observation for target in target_candidates):
            features.add("target_visible")
            features.add("target_located")
        if canonicalize_action_string(plan_state.get("focused_target", "")):
            features.add("target_observed")
            features.add("target_located")
            features.add("target_visible")
        if canonicalize_action_string(plan_state.get("carried_target", "")):
            features.add("holding_target")
            features.add("target_located")
        if plan_state.get("inventory_objects", []):
            features.add("inventory_ready")
            features.add("tool_ready")
        if plan_state.get("placed_targets", []):
            features.add("target_placed")
        recent_actions = [canonicalize_action_string(action) for action in plan_state.get("recent_actions", [])[-6:]]
        if any(action.startswith(prefix) for action in recent_actions for prefix in ["activate ", "connect ", "pour ", "mix ", "use ", "move "]):
            features.add("process_started")
        if plan_state.get("best_score", 0.0) > 0.0 or plan_state.get("measured_temperature") is not None:
            features.add("process_progress")
            features.add("evidence_progress")
            features.add("target_located")
        return features

    def _flatten_execution_candidates(self, task_context: Dict[str, str], plan_state: Dict) -> List[Dict]:
        execution_candidates = []
        current_states = self._scienceworld_state_features(task_context, plan_state)
        def instantiate(atomic_node: Dict) -> Dict:
            desired = self._instantiate_scienceworld_atomic_op(atomic_node, task_context)
            return self._adapt_scienceworld_atomic_to_state(desired, task_context, plan_state)

        for plan_item in plan_state.get("plan", []):
            if plan_item.get("type") == "skill":
                skill_node = self.graph.nodes.get(plan_item["id"], {})
                if self._state_match_ratio(skill_node.get("prestates", []), current_states) < 0.5:
                    for op_id in self._non_core_support_ops(skill_node):
                        if op_id not in self.graph.nodes:
                            continue
                        atomic_node = self.graph.nodes[op_id]
                        execution_candidates.append(
                            {
                                "type": "atomic",
                                "source_skill": plan_item["id"],
                                "source_skill_node": skill_node,
                                "node_id": op_id,
                                "candidate_role": "support",
                                "instantiated": instantiate(atomic_node),
                            }
                        )
                for op_id in skill_node.get("core_ops", []):
                    if op_id not in self.graph.nodes:
                        continue
                    atomic_node = self.graph.nodes[op_id]
                    execution_candidates.append(
                        {
                            "type": "atomic",
                            "source_skill": plan_item["id"],
                            "source_skill_node": skill_node,
                            "node_id": op_id,
                            "candidate_role": "core",
                            "instantiated": instantiate(atomic_node),
                        }
                    )
            elif plan_item.get("id") in self.graph.nodes:
                atomic_node = self.graph.nodes[plan_item["id"]]
                execution_candidates.append(
                    {
                        "type": "atomic",
                        "source_skill": None,
                        "source_skill_node": None,
                        "node_id": plan_item["id"],
                        "candidate_role": "core",
                        "instantiated": instantiate(atomic_node),
                    }
                )
        seen_atomic_ids = {item.get("node_id") for item in execution_candidates if item.get("node_id")}
        for op_id in plan_state.get("retrieved_atomic_ops", []):
            if op_id in seen_atomic_ids or op_id not in self.graph.nodes:
                continue
            atomic_node = self.graph.nodes[op_id]
            execution_candidates.append(
                {
                    "type": "atomic",
                    "source_skill": None,
                    "source_skill_node": None,
                    "node_id": op_id,
                    "candidate_role": "retrieved_atomic",
                    "instantiated": instantiate(atomic_node),
                }
            )
        return execution_candidates

    def _match_scienceworld_action(self, desired_atomic: Dict, valid_actions: List[str]) -> Optional[str]:
        desired_type = desired_atomic.get("action_type", "")
        desired_args = desired_atomic.get("args", {}) or {}
        desired_text = desired_atomic.get("text", "")
        if not valid_actions:
            return None
        desired_type_aliases = {
            "look_at": {"look_at", "examine"},
            "examine": {"look_at", "examine"},
            "look_around": {"look_around"},
            "wait": {"wait"},
            "wait1": {"wait1"},
        }.get(desired_type, {desired_type})
        desired_slots = {
            key: canonicalize_action_string(str(value))
            for key, value in desired_args.items()
            if str(value or "").strip() and not (str(value).startswith("{") and str(value).endswith("}"))
        }
        matches = []
        for action in valid_actions:
            parsed = parse_scienceworld_action(action, task_context={})
            if parsed.action_type not in desired_type_aliases:
                continue
            slot_matches = 0
            for key, target_value in desired_slots.items():
                parsed_value = canonicalize_action_string(parsed.args.get(key, ""))
                if target_value and parsed_value and (
                    target_value in parsed_value
                    or parsed_value in target_value
                    or self._scienceworld_arg_matches_values([target_value], [parsed_value])
                    or (key in {"object", "source", "target"} and self._scienceworld_object_slot_overlap(target_value, parsed_value))
                ):
                    slot_matches += 1
            if desired_slots and slot_matches < len(desired_slots):
                continue
            matches.append((slot_matches, _similarity(desired_text.lower(), action.lower()), action))
        if not matches:
            return None
        matches.sort(key=lambda item: (-item[0], -item[1], item[2].lower()))
        return matches[0][2]

    @staticmethod
    def _scienceworld_object_slot_overlap(left: str, right: str) -> bool:
        left_tokens = set(canonicalize_action_string(left).split())
        right_tokens = set(canonicalize_action_string(right).split())
        if not left_tokens or not right_tokens:
            return False
        return len(left_tokens & right_tokens) / max(1, min(len(left_tokens), len(right_tokens))) >= 0.5

    @classmethod
    def _scienceworld_object_arg_matches(cls, arg_values: Iterable[str], target_values: Iterable[str]) -> bool:
        targets = [canonicalize_action_string(value) for value in target_values if canonicalize_action_string(value)]
        for value in arg_values:
            normalized = canonicalize_action_string(value)
            if not normalized:
                continue
            if cls._scienceworld_arg_matches_values([normalized], targets):
                return True
            if any(cls._scienceworld_object_slot_overlap(normalized, target) for target in targets):
                return True
        return False

    @staticmethod
    def _is_groundable_scienceworld_atomic(desired_atomic: Dict) -> bool:
        action_type = desired_atomic.get("action_type", "")
        args = desired_atomic.get("args", {}) or {}
        required_args = {
            "teleport": ["room"],
            "pick_up": ["object"],
            "focus": ["object"],
            "move": ["object", "destination"],
            "look_at": ["object"],
            "examine": ["object"],
            "read": ["object"],
            "open": ["object"],
            "close": ["object"],
            "activate": ["object"],
            "deactivate": ["object"],
            "disconnect": ["object"],
            "connect": ["source", "target"],
            "pour": ["source", "destination"],
            "mix": ["object"],
            "use": ["object"],
        }.get(action_type, [])
        for key in required_args:
            value = str(args.get(key, "") or "").strip()
            if not value or (value.startswith("{") and value.endswith("}")):
                return False
        return True

    def _advance_cursor_after_action(self, execution_candidates: List[Dict], cursor: int, raw_action: str) -> int:
        if not execution_candidates:
            return 0
        parsed_raw = parse_scienceworld_action(raw_action, task_context={})
        for index in range(max(0, cursor), min(len(execution_candidates), max(0, cursor) + 4)):
            desired = execution_candidates[index]["instantiated"]
            if desired.get("action_type") == parsed_raw.action_type:
                desired_args = desired.get("args", {}) or {}
                raw_args = parsed_raw.args or {}
                if all(
                    not desired_args.get(key)
                    or canonicalize_action_string(str(desired_args.get(key, ""))) in canonicalize_action_string(str(raw_args.get(key, "")))
                    or canonicalize_action_string(str(raw_args.get(key, ""))) in canonicalize_action_string(str(desired_args.get(key, "")))
                    for key in set(desired_args) | set(raw_args)
                ):
                    return index + 1
        return cursor

    def _scienceworld_cursor_after_action(self, task_description: str, plan_state: Dict, action: str) -> int:
        task_context = parse_scienceworld_goal(task_description)
        execution_candidates = self._flatten_execution_candidates(task_context, plan_state)
        return self._advance_cursor_after_action(execution_candidates, int(plan_state.get("cursor", 0)), action)

    @staticmethod
    def _scienceworld_task_values(task_context: Dict, plan_state: Optional[Dict] = None) -> set[str]:
        values = {
            canonicalize_action_string(value)
            for key, value in task_context.items()
            if isinstance(value, str) and key not in {"query", "task_name", "task_type", "task_subtype"}
        }
        values.update(
            canonicalize_action_string(item.get("target", ""))
            for item in task_context.get("conditional_targets", []) or []
            if isinstance(item, dict)
        )
        values.update(
            canonicalize_action_string(value)
            for value in (task_context.get("focus_sequence", []) or []) + (task_context.get("focus_aliases", []) or [])
            if isinstance(value, str)
        )
        if plan_state:
            values.update(canonicalize_action_string(item) for item in plan_state.get("inventory_objects", []) if isinstance(item, str))
        return {value for value in values if value}

    @staticmethod
    def _scienceworld_object_values(task_context: Dict, plan_state: Optional[Dict] = None) -> set[str]:
        keys = ("target_object", "target_seed", "target_object_type", "measurement_device")
        values = {
            canonicalize_action_string(task_context.get(key, ""))
            for key in keys
            if isinstance(task_context.get(key, ""), str)
        }
        values.update(
            canonicalize_action_string(value)
            for value in (task_context.get("focus_sequence", []) or []) + (task_context.get("focus_aliases", []) or [])
            if isinstance(value, str)
        )
        values.update(
            canonicalize_action_string(item.get("target", ""))
            for item in task_context.get("conditional_targets", []) or []
            if isinstance(item, dict)
        )
        if plan_state:
            values.update(canonicalize_action_string(item) for item in plan_state.get("inventory_objects", []) if isinstance(item, str))
            focused = canonicalize_action_string(plan_state.get("focused_target", ""))
            if focused:
                values.add(focused)
        return {value for value in values if value}

    @staticmethod
    def _scienceworld_destination_values(task_context: Dict, plan_state: Optional[Dict] = None) -> set[str]:
        keys = ("target_container", "target_room", "source_room", "delivery_room", "condition_target_room")
        values = {
            canonicalize_action_string(task_context.get(key, ""))
            for key in keys
            if isinstance(task_context.get(key, ""), str)
        }
        values.update(
            canonicalize_action_string(item.get("target", ""))
            for item in task_context.get("conditional_targets", []) or []
            if isinstance(item, dict)
        )
        if plan_state:
            current_room = canonicalize_action_string(plan_state.get("current_room", ""))
            if current_room:
                values.add(current_room)
        return {value for value in values if value}

    @staticmethod
    def _scienceworld_arg_matches_values(arg_values: Iterable[str], target_values: Iterable[str]) -> bool:
        generic_values = {
            "object",
            "thing",
            "target object",
            "target room",
            "target container",
            "substance",
            "room",
            "different room",
            "inventory",
        }
        targets = [canonicalize_action_string(value) for value in target_values if canonicalize_action_string(value)]
        for arg_value in arg_values:
            raw_value = str(arg_value or "").strip()
            if raw_value.startswith("{") and raw_value.endswith("}"):
                continue
            normalized = canonicalize_action_string(raw_value)
            if not normalized or normalized in generic_values:
                continue
            normalized_tokens = set(normalized.split())
            for target in targets:
                if target in generic_values:
                    continue
                target_tokens = set(target.split())
                if normalized == target:
                    return True
                if len(normalized_tokens) > 1 and normalized in target:
                    return True
                if len(target_tokens) > 1 and target in normalized:
                    return True
                if len(normalized_tokens) > 1 and len(target_tokens) > 1 and len(normalized_tokens & target_tokens) >= 2:
                    return True
        return False

    def _scienceworld_action_graph_evidence(self, action: Optional[str], task_context: Dict, plan_state: Dict) -> bool:
        if not action:
            return False
        parsed = parse_scienceworld_action(action, task_context={})
        args = parsed.args or {}
        graph_objects = self._scienceworld_graph_arg_values(plan_state, {"object", "source", "target"})
        graph_destinations = self._scienceworld_graph_arg_values(plan_state, {"destination", "room"})
        if parsed.action_type in {"look_around", "wait", "wait1"}:
            return True
        if parsed.action_type == "teleport":
            return self._scienceworld_arg_matches_values([str(args.get("room", ""))], graph_destinations)
        if parsed.action_type in {"focus", "pick_up", "look_at", "examine", "read", "use", "eat", "put_down"}:
            return self._scienceworld_object_arg_matches(
                [str(args.get("object", "")), str(args.get("target", ""))],
                graph_objects,
            )
        if parsed.action_type == "move":
            return (
                self._scienceworld_object_arg_matches([str(args.get("object", ""))], graph_objects)
                and self._scienceworld_arg_matches_values([str(args.get("destination", ""))], graph_destinations | self._scienceworld_destination_values(task_context, plan_state))
            )
        if parsed.action_type == "connect":
            return self._scienceworld_object_arg_matches(
                [str(args.get("source", "")), str(args.get("target", ""))],
                graph_objects,
            )
        if parsed.action_type == "pour":
            return self._scienceworld_object_arg_matches([str(args.get("source", ""))], graph_objects)
        if parsed.action_type in {"mix", "activate", "deactivate", "disconnect"}:
            return self._scienceworld_object_arg_matches([str(args.get("object", ""))], graph_objects)
        if parsed.action_type in {"open", "close"}:
            return self._scienceworld_arg_matches_values([str(args.get("object", ""))], graph_objects | graph_destinations)
        return self._scienceworld_arg_matches_values(
            [str(value) for value in args.values() if str(value or "").strip()],
            graph_objects | graph_destinations,
        )

    def _scienceworld_graph_actions(self, task_description: str, plan_state: Dict) -> List[Dict]:
        task_context = parse_scienceworld_goal(task_description)
        valid_actions = self._valid_scienceworld_actions(plan_state)
        execution_candidates = self._flatten_execution_candidates(task_context, plan_state)
        if not execution_candidates:
            return []
        current_states = self._scienceworld_state_features(task_context, plan_state)
        cursor = int(plan_state.get("cursor", 0))
        if cursor >= len(execution_candidates):
            cursor = max(0, len(execution_candidates) - 1)
        window_end = min(len(execution_candidates), cursor + 8)
        actions = []
        for index in range(cursor, window_end):
            candidate = execution_candidates[index]
            skill_node = candidate.get("source_skill_node") or {}
            candidate_role = candidate.get("candidate_role", "core")
            if candidate_role == "core" and self._state_match_ratio(skill_node.get("prestates", []), current_states) < 0.5:
                continue
            if not self._is_groundable_scienceworld_atomic(candidate["instantiated"]):
                continue
            matched = self._match_scienceworld_action(candidate["instantiated"], valid_actions)
            if matched and not self._scienceworld_action_blocked(plan_state, matched):
                graph_grounded = candidate["instantiated"].get("action_type") == "teleport"
                if not graph_grounded and not self._scienceworld_action_has_task_evidence(matched, task_context, plan_state):
                    continue
                actions.append({
                    "action": matched,
                    "decision_type": "graph_match",
                    "candidate": candidate,
                    "advance_to_cursor": self._advance_cursor_after_action(execution_candidates, index, matched),
                })
        return actions

    def _scienceworld_edge_actions(self, task_description: str, plan_state: Dict) -> List[Dict]:
        if not self.use_graph_edges:
            return []
        task_context = parse_scienceworld_goal(task_description)
        valid_actions = self._valid_scienceworld_actions(plan_state)
        execution_candidates = self._flatten_execution_candidates(task_context, plan_state)
        if not execution_candidates:
            return []
        cursor = int(plan_state.get("cursor", 0))
        if cursor >= len(execution_candidates):
            cursor = max(0, len(execution_candidates) - 1)
        candidate = execution_candidates[cursor]
        neighbor_nodes: List[Dict] = []
        current_states = self._scienceworld_state_features(task_context, plan_state)
        skill_node = candidate.get("source_skill_node") or {}
        support_needed = (
            candidate.get("candidate_role") == "core"
            and self._grounded_state_match_ratio(skill_node.get("prestates", []), current_states) < 0.5
        )
        recovery_needed = self._grounded_recent_stuck(plan_state)
        edge_requests = []
        if support_needed:
            edge_requests.append((candidate["node_id"], "supports", "in", "atomic"))
        if recovery_needed:
            edge_requests.append((candidate["node_id"], "recovers_with", "out", ""))
        if candidate.get("source_skill"):
            if support_needed:
                edge_requests.extend(
                    [
                        (candidate["source_skill"], "supports", "in", "atomic"),
                        (candidate["source_skill"], "supports", "out", "atomic"),
                    ]
                )
            if recovery_needed:
                edge_requests.append((candidate["source_skill"], "recovers_with", "out", ""))
            if not support_needed and not recovery_needed and cursor >= len(execution_candidates) - 1:
                edge_requests.extend(
                    [
                        (candidate["source_skill"], "can_follow", "out", "skill"),
                        (candidate["source_skill"], "compatible_with", "out", "skill"),
                    ]
                )
        for node_id, edge_type, direction, node_type in edge_requests:
            neighbor_nodes.extend(
                self._grounded_subgraph_neighbors(plan_state, node_id, edge_type, direction=direction, node_type=node_type or None)
            )
        seen = set()
        actions = []
        for neighbor in sorted(neighbor_nodes, key=lambda item: (-item.get("edge_confidence", 0.0), -item.get("edge_count", 0))):
            node_id = neighbor.get("node_id")
            if node_id in seen:
                continue
            seen.add(node_id)
            if neighbor.get("node_type") == "atomic":
                desired = self._instantiate_scienceworld_atomic_op(neighbor, task_context)
                if not self._is_groundable_scienceworld_atomic(desired):
                    continue
                matched = self._match_scienceworld_action(desired, valid_actions)
                if matched and not self._scienceworld_action_blocked(plan_state, matched):
                    graph_grounded = self._scienceworld_action_graph_evidence(matched, task_context, plan_state)
                    if not graph_grounded and not self._scienceworld_action_has_task_evidence(matched, task_context, plan_state):
                        continue
                    actions.append({
                        "action": matched,
                        "decision_type": "graph_edge",
                        "candidate": candidate,
                        "advance_to_cursor": self._advance_cursor_after_action(execution_candidates, cursor, matched),
                    })
            elif neighbor.get("node_type") == "skill":
                skill_node = self.graph.nodes.get(node_id, {})
                for op_id in self._non_core_support_ops(skill_node) + list(skill_node.get("core_ops", [])):
                    if op_id not in self.graph.nodes:
                        continue
                    desired = self._instantiate_scienceworld_atomic_op(self.graph.nodes[op_id], task_context)
                    if not self._is_groundable_scienceworld_atomic(desired):
                        continue
                    matched = self._match_scienceworld_action(desired, valid_actions)
                    if matched and not self._scienceworld_action_blocked(plan_state, matched):
                        graph_grounded = self._scienceworld_action_graph_evidence(matched, task_context, plan_state)
                        if not graph_grounded and not self._scienceworld_action_has_task_evidence(matched, task_context, plan_state):
                            continue
                        actions.append({
                            "action": matched,
                            "decision_type": "graph_edge",
                            "candidate": candidate,
                            "advance_to_cursor": self._advance_cursor_after_action(execution_candidates, cursor, matched),
                        })
        return actions

    def _scienceworld_atomic_shortlist(self, task_description: str, plan_state: Dict) -> List[str]:
        task_context = parse_scienceworld_goal(task_description)
        valid_actions = self._valid_scienceworld_actions(plan_state)
        if not valid_actions:
            return []
        ranked_candidates: List[Tuple[int, str]] = []
        seen = set()

        def add(action: Optional[str], priority: int) -> None:
            if not action or self._scienceworld_action_blocked(plan_state, action):
                return
            key = self.sanitize_action(action)
            if key in seen:
                return
            seen.add(key)
            no_progress, recent_count = self._scienceworld_recent_penalty(plan_state, action)
            ranked_candidates.append((priority + no_progress * 3 + recent_count * 2, action))

        def add_graph_item(item: Dict, priority: int) -> None:
            action = item.get("action")
            candidate = item.get("candidate") or {}
            instantiated = candidate.get("instantiated") or {}
            poststates = set()
            node_id = candidate.get("node_id")
            if node_id in self.graph.nodes:
                poststates.update(self.graph.nodes[node_id].get("poststates", []) or [])
            poststates.update(instantiated.get("poststates", []) or [])
            missing_gain = len(poststates - self._scienceworld_state_features(task_context, plan_state))
            add(action, max(0, priority - missing_gain))

        for item in self._scienceworld_edge_actions(task_description, plan_state):
            add_graph_item(item, 0)
        for item in self._scienceworld_graph_actions(task_description, plan_state):
            add_graph_item(item, 1)

        for op_id in plan_state.get("retrieved_atomic_ops", [])[:12]:
            if op_id not in self.graph.nodes:
                continue
            node = self.graph.nodes[op_id]
            desired = self._adapt_scienceworld_atomic_to_state(
                self._instantiate_scienceworld_atomic_op(node, task_context),
                task_context,
                plan_state,
            )
            if not self._is_groundable_scienceworld_atomic(desired):
                continue
            matched = self._match_scienceworld_action(desired, valid_actions)
            graph_grounded = self._scienceworld_action_graph_evidence(matched, task_context, plan_state)
            if graph_grounded or self._scienceworld_action_has_task_evidence(matched, task_context, plan_state):
                add(matched, 2)

        execution_candidates = self._flatten_execution_candidates(task_context, plan_state)
        cursor = int(plan_state.get("cursor", 0))
        for item in execution_candidates[cursor : cursor + 8]:
            if not self._is_groundable_scienceworld_atomic(item["instantiated"]):
                continue
            matched = self._match_scienceworld_action(item["instantiated"], valid_actions)
            graph_grounded = self._scienceworld_action_graph_evidence(matched, task_context, plan_state)
            if graph_grounded or self._scienceworld_action_has_task_evidence(matched, task_context, plan_state):
                add(matched, 3)

        for action in self._scienceworld_graph_context_actions(task_description, plan_state, valid_actions):
            add(action, 5)

        for fallback in ["look around", "wait1", "wait"]:
            if fallback in valid_actions:
                add(fallback, 7)

        ranked_candidates.sort(key=lambda item: (item[0], item[1].lower()))
        return [action for _priority, action in ranked_candidates[:18]]

    def _scienceworld_graph_arg_values(self, plan_state: Dict, slots: Optional[set[str]] = None) -> set[str]:
        values = set()
        for item in plan_state.get("plan", []):
            if item.get("type") == "skill":
                node = self.graph.nodes.get(item.get("id"), {})
                for slot, raw_values in (node.get("arg_candidates", {}) or {}).items():
                    if slots is not None and slot not in slots:
                        continue
                    if isinstance(raw_values, dict):
                        for nested_values in raw_values.values():
                            if isinstance(nested_values, list):
                                values.update(canonicalize_action_string(str(value)) for value in nested_values)
                    elif isinstance(raw_values, list):
                        values.update(canonicalize_action_string(str(value)) for value in raw_values)
        for op_id in plan_state.get("retrieved_atomic_ops", [])[:12]:
            node = self.graph.nodes.get(op_id, {})
            for slot, value in (node.get("args", {}) or {}).items():
                if slots is not None and slot not in slots:
                    continue
                values.add(canonicalize_action_string(str(value)))
        return {value for value in values if value and not (value.startswith("{") and value.endswith("}"))}

    def _scienceworld_action_has_task_evidence(self, action: Optional[str], task_context: Dict, plan_state: Dict) -> bool:
        if not action:
            return False
        parsed = parse_scienceworld_action(action, task_context={})
        if parsed.action_type in {"look_around", "wait", "wait1"}:
            return True
        object_values = self._scienceworld_object_values(task_context, plan_state)
        destination_values = self._scienceworld_destination_values(task_context, plan_state)
        args = parsed.args or {}
        if parsed.action_type == "teleport":
            return self._scienceworld_arg_matches_values([str(args.get("room", ""))], destination_values)
        if parsed.action_type in {"focus", "pick_up", "look_at", "examine", "read", "use", "eat", "put_down"}:
            return self._scienceworld_object_arg_matches([str(args.get("object", ""))], object_values)
        if parsed.action_type == "move":
            object_match = self._scienceworld_object_arg_matches([str(args.get("object", ""))], object_values)
            destination_match = self._scienceworld_arg_matches_values([str(args.get("destination", ""))], destination_values)
            return object_match and (destination_match or not destination_values)
        if parsed.action_type == "pour":
            source_match = self._scienceworld_object_arg_matches([str(args.get("source", ""))], object_values)
            destination_match = self._scienceworld_arg_matches_values([str(args.get("destination", ""))], destination_values)
            return source_match and (destination_match or not destination_values)
        if parsed.action_type == "connect":
            return (
                self._scienceworld_object_arg_matches([str(args.get("source", ""))], object_values)
                or self._scienceworld_object_arg_matches([str(args.get("target", ""))], object_values)
            )
        if parsed.action_type in {"open", "close", "activate", "deactivate", "disconnect", "mix"}:
            return self._scienceworld_object_arg_matches([str(args.get("object", ""))], object_values | destination_values)
        return self._scienceworld_arg_matches_values(
            [str(value) for value in args.values() if str(value or "").strip()],
            self._scienceworld_task_values(task_context, plan_state),
        )

    def _scienceworld_graph_context_actions(self, task_description: str, plan_state: Dict, valid_actions: List[str]) -> List[str]:
        task_context = parse_scienceworld_goal(task_description)
        preferred_action_types = set()
        for op_id in plan_state.get("retrieved_atomic_ops", [])[:8]:
            node = self.graph.nodes.get(op_id, {})
            if node.get("action_type"):
                preferred_action_types.add(node["action_type"])
        selected = []
        for action in valid_actions:
            if self._scienceworld_action_blocked(plan_state, action):
                continue
            parsed = parse_scienceworld_action(action, task_context={})
            if parsed.action_type not in preferred_action_types:
                continue
            if self._scienceworld_action_graph_evidence(action, task_context, plan_state):
                selected.append(action)
        return selected[:2]

    def choose_action(self, task_description: str, observation: str, plan_state: Dict) -> Dict:
        plan_state.setdefault("searched_rooms", [])
        plan_state.setdefault("current_room", self.extract_current_room(observation))
        plan_state.setdefault("looked_in_room", False)

        recent_actions = plan_state.get("recent_actions", [])[-6:]
        task_context = parse_scienceworld_goal(task_description)
        guidance = self._format_skill_guidance(plan_state)
        state_summary = self._scienceworld_state_summary(task_context, plan_state, observation)
        valid_actions = self._valid_scienceworld_actions(plan_state)
        shortlist = self._scienceworld_atomic_shortlist(task_description, plan_state)

        if re.search(r"ambiguous request", observation or "", re.IGNORECASE):
            numeric = next((action for action in valid_actions if action.strip().isdigit()), "")
            if numeric:
                return {
                    "action": numeric,
                    "decision_type": "graph_disambiguate",
                    "candidate": None,
                    "advance_to_cursor": self._scienceworld_cursor_after_action(task_description, plan_state, numeric),
                }

        if plan_state.get("llm_calls", 0) >= self.max_llm_calls_per_episode:
            for action in shortlist:
                if not self._scienceworld_action_blocked(plan_state, action):
                    return {
                        "action": action,
                        "decision_type": "graph_budget_fallback",
                        "candidate": None,
                        "advance_to_cursor": self._scienceworld_cursor_after_action(task_description, plan_state, action),
                    }
            fallback = "wait1" if recent_actions and recent_actions[-1] == "look around" else "look around"
            return self._scienceworld_simple_action(fallback, "hard_fallback")

        candidate_actions = shortlist or valid_actions[:20]
        graph_candidate = candidate_actions[0] if candidate_actions else ""
        should_call_llm = (
            plan_state.get("llm_calls", 0) == 0
            or not graph_candidate
            or not self._scienceworld_is_graph_action(graph_candidate)
        )
        if graph_candidate and not should_call_llm:
            return {
                "action": graph_candidate,
                "decision_type": "graph_grounded",
                "candidate": None,
                "advance_to_cursor": self._scienceworld_cursor_after_action(task_description, plan_state, graph_candidate),
            }

        prompt = self._build_scienceworld_decision_prompt(
            task_description=task_description,
            task_context=task_context,
            guidance=guidance,
            state_summary=state_summary,
            recent_actions=recent_actions,
            observation=observation,
            candidate_actions=candidate_actions,
        )
        response = self.llm.chat([{"role": "user", "content": prompt}], temperature=0.1, max_tokens=180)
        plan_state["llm_calls"] = plan_state.get("llm_calls", 0) + 1
        action = self.sanitize_action(self._parse_llm_action(response))
        if action not in candidate_actions:
            parsed_action = parse_scienceworld_action(action, {})
            matched = self._match_scienceworld_action(
                {
                    "text": action,
                    "canonical": canonicalize_action_string(action),
                    "action_type": parsed_action.action_type,
                    "args": parsed_action.args,
                },
                candidate_actions,
            )
            action = matched or (candidate_actions[0] if candidate_actions else "look around")
        return {
            "action": action,
            "decision_type": "llm_skillgraph",
            "candidate": None,
            "advance_to_cursor": self._scienceworld_cursor_after_action(task_description, plan_state, action),
        }
