import json
import re
from collections import Counter, defaultdict
import math
from typing import Callable, Dict, List, Optional, Tuple

from .atomic_extractor import (
    canonicalize_action_string,
    infer_alfworld_task_type,
    infer_scienceworld_task_subtype,
    infer_scienceworld_task_type,
    infer_webshop_task_type,
    parse_alfworld_action,
    parse_alfworld_goal,
    parse_scienceworld_action,
    parse_scienceworld_goal,
    parse_webshop_action,
    parse_webshop_goal,
)
from .atomic_schema import AtomicOp, TrajectoryRecord
from .llm_api import OpenAILLM
from .skill_schema import Skill


def load_alfworld_seed_trajectories(memory_paths: List[str]) -> Dict[str, List[TrajectoryRecord]]:
    grouped = {"success": [], "failure": []}
    memories = []
    for path in memory_paths:
        memories.extend(json.load(open(path, "r")))
    for memory in memories:
        refined = memory.get("content", {}).get("refined_trajectory")
        goal = memory.get("content", {}).get("task_meta", {}).get("original_goal", "")
        task_type = infer_alfworld_task_type(goal)
        success = memory.get("tags", {}).get("outcome") == "Success"
        strategic = memory.get("content", {}).get("strategic_guidelines") or {}
        failure_hints = []
        if isinstance(strategic, dict):
            failure_hints = strategic.get("mistakes_to_avoid", []) or strategic.get("strategic_guidelines", {}).get("mistakes_to_avoid", []) or []
        if not isinstance(refined, dict):
            if not success:
                grouped["failure"].append(
                    TrajectoryRecord(
                        task_id=memory.get("memory_id", memory.get("origin_env_id", f"{task_type}_{len(grouped['failure'])}")),
                        env_name="alfworld",
                        task_description=goal,
                        task_type=task_type,
                        steps=[],
                        success=False,
                        metadata={"failure_hints": failure_hints},
                    )
                )
            continue
        steps = []
        for raw_step in refined.get("refined_trajectory", []):
            action = raw_step.get("action", "")
            if not action:
                continue
            steps.append(
                {
                    "step_id": raw_step.get("step_index", len(steps)),
                    "obs_before": raw_step.get("critical_observation", ""),
                    "action": action,
                    "obs_after": raw_step.get("critical_observation", ""),
                    "reward": 0.0,
                    "done": False,
                    "info": {"reasoning": raw_step.get("reasoning", "")},
                }
            )
        if not steps:
            continue
        grouped["success" if success else "failure"].append(
            TrajectoryRecord(
                task_id=memory.get("memory_id", memory.get("origin_env_id", f"{task_type}_{len(grouped['success'])}")),
                env_name="alfworld",
                task_description=goal,
                task_type=task_type,
                steps=steps,
                success=success,
                metadata={"failure_hints": failure_hints},
            )
        )
    return grouped


def load_webshop_seed_trajectories(memory_paths: List[str]) -> Dict[str, List[TrajectoryRecord]]:
    grouped = {"success": [], "failure": []}
    memories = []
    for path in memory_paths:
        memories.extend(json.load(open(path, "r")))
    for memory in memories:
        goal = memory.get("content", {}).get("task_meta", {}).get("original_goal", "")
        task_type = infer_webshop_task_type(goal)
        success = memory.get("tags", {}).get("outcome") == "Success"
        strategic = memory.get("content", {}).get("strategic_guidelines") or {}
        if isinstance(strategic, dict) and "strategic_guidelines" in strategic:
            strategic = strategic["strategic_guidelines"]
        failure_hints = strategic.get("mistakes_to_avoid", []) if isinstance(strategic, dict) else []
        refined = memory.get("content", {}).get("refined_trajectory")
        trajectory_payload = refined.get("refined_trajectory", []) if isinstance(refined, dict) else []
        steps = []
        for raw_step in trajectory_payload:
            action = raw_step.get("action", "")
            if not action:
                continue
            steps.append(
                {
                    "step_id": raw_step.get("step_index", len(steps)),
                    "obs_before": raw_step.get("critical_observation", ""),
                    "action": action,
                    "obs_after": raw_step.get("critical_observation", ""),
                    "reward": 0.0,
                    "done": False,
                    "info": {"reasoning": raw_step.get("reasoning", "")},
                }
            )
        grouped["success" if success else "failure"].append(
            TrajectoryRecord(
                task_id=memory.get("memory_id", memory.get("origin_env_id", f"{task_type}_{len(grouped['success'])}")),
                env_name="webshop",
                task_description=goal,
                task_type=task_type,
                steps=steps,
                success=success,
                metadata={"failure_hints": failure_hints},
            )
        )
    return grouped


def _extract_json_object(text: str) -> Dict:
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


def _llm_rewrite_scienceworld_refined_action(
    task_description: str,
    critical_observation: str,
    action: str,
    llm: Optional[OpenAILLM],
    cache: Dict[str, List[str]],
) -> List[str]:
    if llm is None:
        return []
    cache_key = json.dumps(
        {
            "task": task_description,
            "obs": critical_observation[:240],
            "action": action,
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    if cache_key in cache:
        return cache[cache_key]
    prompt = (
        "You normalize ScienceWorld memory steps into executable ScienceWorld actions.\n"
        "Given a task, an observation summary, and one abstract memory step, return a JSON object with key 'actions'.\n"
        "The value must be a list of 0 to 4 executable ScienceWorld actions.\n"
        "Allowed action forms are only:\n"
        "- look around\n"
        "- wait1\n"
        "- wait\n"
        "- teleport to ROOM\n"
        "- pick up OBJECT\n"
        "- focus on OBJECT\n"
        "- move OBJECT to DESTINATION\n"
        "- look at OBJECT\n"
        "- examine OBJECT\n"
        "- read OBJECT\n"
        "- open OBJECT\n"
        "- close OBJECT\n"
        "- activate OBJECT\n"
        "- deactivate OBJECT\n"
        "- connect SOURCE to TARGET\n"
        "- pour SOURCE into DESTINATION\n"
        "- mix OBJECT\n"
        "- use OBJECT on TARGET\n"
        "If the step is only commentary, planning, or high-level summary, return {'actions': []}.\n"
        "Do not include explanations.\n\n"
        f"Task:\n{task_description}\n\n"
        f"Observation summary:\n{critical_observation}\n\n"
        f"Memory step:\n{action}\n"
    )
    response = llm.chat([{"role": "user", "content": prompt}], temperature=0.0, max_tokens=180)
    payload = _extract_json_object(response)
    actions = payload.get("actions", []) if isinstance(payload, dict) else []
    outputs = []
    for candidate in actions:
        normalized = " ".join(str(candidate).strip().split())
        if normalized:
            parsed = parse_scienceworld_action(normalized, task_context={})
            if parsed.action_type != "unknown":
                outputs.append(normalized)
    cache[cache_key] = outputs
    return outputs


def load_scienceworld_seed_trajectories(memory_path: str, llm: Optional[OpenAILLM] = None) -> Dict[str, List[TrajectoryRecord]]:
    memories = json.load(open(memory_path, "r"))
    grouped = {"success": [], "failure": []}
    llm_cache: Dict[str, List[str]] = {}
    for memory in memories:
        content = memory.get("content", {}) or {}
        task_meta = content.get("task_meta", {}) or {}
        goal = task_meta.get("original_goal", "")
        origin_env_id = memory.get("origin_env_id", "")
        task_name = origin_env_id.split(":", 1)[0] if ":" in origin_env_id else ""
        task_type = infer_scienceworld_task_type(task_name or goal)
        success = memory.get("tags", {}).get("outcome") == "Success"
        strategic = content.get("strategic_guidelines") or {}
        failure_hints = strategic.get("mistakes_to_avoid", []) if isinstance(strategic, dict) else []
        steps = []
        raw_trajectory = content.get("trajectory") or content.get("interaction_trajectory") or []
        if isinstance(raw_trajectory, list) and raw_trajectory:
            for raw_step in raw_trajectory:
                action = (raw_step or {}).get("action", "")
                if not action:
                    continue
                atomic_op = parse_scienceworld_action(action, task_context={})
                if atomic_op.action_type == "unknown":
                    continue
                steps.append(
                    {
                        "step_id": raw_step.get("step_id", raw_step.get("step_index", len(steps))),
                        "obs_before": raw_step.get("obs_before", raw_step.get("observation_before", "")),
                        "action": action,
                        "obs_after": raw_step.get("obs_after", raw_step.get("observation_after", "")),
                        "reward": raw_step.get("reward", 0.0),
                        "done": raw_step.get("done", False),
                        "info": raw_step.get("info", {}),
                    }
                )
        if not steps:
            refined = content.get("refined_trajectory")
            trajectory_payload = refined.get("refined_trajectory", []) if isinstance(refined, dict) else []
            for raw_step in trajectory_payload:
                raw_action = raw_step.get("action", "")
                expanded_actions = _expand_scienceworld_memory_action(raw_action)
                if llm is not None and (not expanded_actions or not re.match(r"^(look around|wait1|wait|teleport to |pick up |focus on |move |look at |examine |read |open |close |activate |deactivate |connect |pour |mix |use )", raw_action.strip().lower())):
                    llm_actions = _llm_rewrite_scienceworld_refined_action(
                        task_description=goal,
                        critical_observation=raw_step.get("critical_observation", ""),
                        action=raw_action,
                        llm=llm,
                        cache=llm_cache,
                    )
                    if llm_actions:
                        expanded_actions = llm_actions
                for action in expanded_actions:
                    atomic_op = parse_scienceworld_action(action, task_context={})
                    if atomic_op.action_type == "unknown":
                        continue
                    steps.append(
                        {
                            "step_id": raw_step.get("step_index", len(steps)),
                            "obs_before": raw_step.get("critical_observation", ""),
                            "action": action,
                            "obs_after": raw_step.get("critical_observation", ""),
                            "reward": 0.0,
                            "done": False,
                            "info": {"reasoning": raw_step.get("reasoning", "")},
                        }
                    )
        if not steps and success:
            continue
        grouped["success" if success else "failure"].append(
            TrajectoryRecord(
                task_id=memory.get("memory_id", origin_env_id or f"{task_type}_{len(grouped['success'])}"),
                env_name="scienceworld",
                task_description=goal,
                task_type=task_type,
                steps=steps,
                success=success,
                metadata={
                    "failure_hints": failure_hints,
                    "task_name": task_name,
                    "origin_env_id": origin_env_id,
                },
            )
        )
    return grouped


def _scienceworld_split_compound_action(action: str) -> List[str]:
    text = " ".join((action or "").strip().split())
    if not text:
        return []
    text = re.sub(r"\bstart_episode\b", "start episode", text, flags=re.IGNORECASE)
    text = re.sub(r"\band then\b", " then ", text, flags=re.IGNORECASE)
    text = re.sub(r"\bthen\b", " | ", text, flags=re.IGNORECASE)
    if not re.search(r"\b(?:pick up|take|retrieve|acquire|get|place|put|move|go|navigate|return|teleport|focus|measure|use|test|open|close|activate|deactivate|connect|pour|mix|wait|look)\b", text, re.IGNORECASE):
        return [text]
    text = re.sub(r"\band\b", " | ", text, flags=re.IGNORECASE)
    parts = [part.strip(" .,\t") for part in text.split("|") if part.strip(" .,\t")]
    return parts or [text]


def _scienceworld_room_from_text(text: str) -> str:
    match = re.search(
        r"\b(kitchen|foundry|workshop|bathroom|outside|living room|bedroom|greenhouse|art studio|hallway)\b",
        text,
        re.IGNORECASE,
    )
    if match:
        return match.group(1)
    if re.search(r"\boutside (?:area|location)\b", text, re.IGNORECASE):
        return "outside"
    return ""


def _scienceworld_clean_object_phrase(text: str) -> str:
    text = re.sub(r"\b(?:the|a|an|one)\b", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"\b(?:correct|target|goal|required|specific|identified|selected)\b", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"\b(?:object|item|thing)\b$", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text).strip(" ,.")
    return text


def _normalize_scienceworld_refined_clause(clause: str) -> List[str]:
    text = " ".join((clause or "").strip().split())
    lowered = text.lower()
    if not text:
        return []

    if lowered in {"start_episode", "start episode", "start"}:
        return []

    room = _scienceworld_room_from_text(text)
    room_match = re.search(
        r"(?:go|navigate|return|teleport|move)\s+(?:back\s+)?to\s+(?:the\s+)?(.+)$",
        text,
        re.IGNORECASE,
    )
    if room_match and room:
        return [f"teleport to {room}"]

    place_match = re.search(
        r"^(?:place|put|move)\s+(.+?)\s+(?:inside|into|in|on|to)\s+(.+?)$",
        text,
        re.IGNORECASE,
    )
    if place_match:
        obj = _scienceworld_clean_object_phrase(place_match.group(1))
        dst = _scienceworld_clean_object_phrase(place_match.group(2))
        if obj and dst:
            return [f"move {obj} to {dst}"]

    measure_match = re.search(
        r"^(?:measure|test|check|determine)\s+(?:the\s+)?(?:temperature|melting point|conductivity)?(?:\s+of)?\s+(.+?)(?:\s+with\s+(.+))?$",
        text,
        re.IGNORECASE,
    )
    if measure_match and not lowered.startswith("determine if "):
        obj = _scienceworld_clean_object_phrase(measure_match.group(1))
        tool = _scienceworld_clean_object_phrase(measure_match.group(2) or "")
        if obj and tool:
            return [f"use {tool} on {obj}"]
        if obj:
            return [f"focus on {obj}"]

    focus_match = re.search(r"(?:focus|look|examine|inspect|identify|locate)\s+(?:and\s+)?(?:focus\s+)?on\s+(.+)$", text, re.IGNORECASE)
    if focus_match:
        obj = _scienceworld_clean_object_phrase(focus_match.group(1))
        if obj:
            return [f"focus on {obj}"]

    locate_match = re.search(r"^(?:locate|find|search for|identify)\s+(.+)$", text, re.IGNORECASE)
    if locate_match:
        obj = _scienceworld_clean_object_phrase(locate_match.group(1))
        if obj and not any(word in obj.lower().split() for word in {"goal", "room", "layout", "environment"}):
            return [f"focus on {obj}"]

    take_match = re.search(r"^(?:take|gather|acquire|collect|retrieve|get)\s+(.+?)(?:\s+from\s+(.+))?$", text, re.IGNORECASE)
    if take_match:
        obj = _scienceworld_clean_object_phrase(take_match.group(1))
        if obj:
            return [f"pick up {obj}"]

    meta_prefixes = [
        "observe ",
        "monitor ",
        "survey ",
        "evaluate ",
        "prepare ",
        "start episode",
        "start ",
    ]
    if any(lowered.startswith(prefix) for prefix in meta_prefixes):
        if any(token in lowered for token in ["room", "surrounding", "environment", "layout", "initial", "starting"]):
            return ["look around"]
        return []

    room_match = re.search(
        r"(?:go|navigate|return|teleport)\s+to\s+(the\s+)?(kitchen|foundry|workshop|bathroom|outside|living room|bedroom|greenhouse|art studio|hallway)",
        lowered,
        re.IGNORECASE,
    )
    if room_match:
        room = room_match.group(2)
        return [f"teleport to {room}"]

    if lowered.startswith("take "):
        text = "pick up " + text[5:]
        lowered = text.lower()
    elif lowered.startswith("gather "):
        text = "pick up " + text[7:]
        lowered = text.lower()
    elif lowered.startswith("acquire "):
        text = "pick up " + text[8:]
        lowered = text.lower()
    elif lowered.startswith("collect "):
        text = "pick up " + text[8:]
        lowered = text.lower()
    elif lowered.startswith("retrieve "):
        text = "pick up " + text[9:]
        lowered = text.lower()

    quantity_match = re.match(r"pick up\s+(?:a|an|the|one|two|three|four|five)\s+(.+)$", lowered)
    if quantity_match:
        noun = quantity_match.group(1).strip()
        noun = re.sub(r"\bseeds\b", "seed", noun)
        noun = re.sub(r"\bplants\b", "plant", noun)
        return [f"pick up {noun}"]

    if lowered.startswith("plant ") and " in " in lowered:
        plant_body = re.sub(r"^plant\s+", "", text, flags=re.IGNORECASE)
        parts = re.split(r"\s+in\s+", plant_body, maxsplit=1, flags=re.IGNORECASE)
        if len(parts) == 2:
            obj, dst = parts
            return [f"move {obj.strip()} to {dst.strip()}"]

    mix_match = re.search(r"mix(?: contents of)?(?: the)?\s+(.+)$", lowered, re.IGNORECASE)
    if mix_match:
        obj = mix_match.group(1).strip()
        obj = re.sub(r"^(of\s+)", "", obj)
        return [f"mix {obj}"]

    pour_match = re.search(r"pour\s+(.+?)\s+into\s+(.+)$", text, re.IGNORECASE)
    if pour_match:
        src = pour_match.group(1).strip()
        dst = pour_match.group(2).strip()
        dst = re.sub(r"\bit\b$", "", dst, flags=re.IGNORECASE).strip()
        if src and dst:
            return [f"pour {src} into {dst}"]

    move_activate_match = re.search(r"move\s+(.+?)\s+to\s+(.+?)\s+and\s+activate\s+(.+)$", text, re.IGNORECASE)
    if move_activate_match:
        obj = move_activate_match.group(1).strip()
        dst = move_activate_match.group(2).strip()
        act = move_activate_match.group(3).strip()
        return [f"move {obj} to {dst}", f"activate {act}"]

    if lowered.startswith("open ") and " and move " in lowered and " to " in lowered:
        open_part, move_part = re.split(r"\band move\b", text, maxsplit=1, flags=re.IGNORECASE)
        results = [open_part.strip()]
        move_part = "move " + move_part.strip()
        results.extend(_normalize_scienceworld_refined_clause(move_part))
        return [item for item in results if item]

    if lowered.startswith("close ") and " wait" in lowered:
        close_obj = re.sub(r"\band.*$", "", text, flags=re.IGNORECASE).strip()
        return [close_obj, "wait1"]

    if lowered.startswith("focus on "):
        return [text]
    if lowered.startswith("pick up "):
        return [text]
    if lowered.startswith("go to "):
        room = _scienceworld_room_from_text(text)
        return [f"teleport to {room}"] if room else []
    if lowered.startswith("teleport to "):
        return [text]
    if lowered.startswith("move ") and " to " in lowered:
        return [text]
    if lowered.startswith("look around"):
        return ["look around"]
    if lowered.startswith("look at "):
        return [text]
    if lowered.startswith("examine "):
        return [text]
    if lowered.startswith("read "):
        return [text]
    if lowered.startswith("open "):
        return [text]
    if lowered.startswith("close "):
        return [text]
    if lowered.startswith("activate "):
        return [text]
    if lowered.startswith("deactivate "):
        return [text]
    if lowered.startswith("disconnect "):
        return [text]
    if lowered.startswith("connect ") and " to " in lowered:
        return [text]
    if lowered.startswith("pour ") and " into " in lowered:
        return [text]
    if lowered.startswith("mix "):
        return [text]
    if lowered.startswith("use ") and " on " in lowered:
        return [text]
    if lowered in {"wait", "wait1"}:
        return [lowered]
    if lowered.startswith("wait "):
        return ["wait1"]
    return []


def _expand_scienceworld_memory_action(action: str) -> List[str]:
    outputs: List[str] = []
    for clause in _scienceworld_split_compound_action(action):
        outputs.extend(_normalize_scienceworld_refined_clause(clause))
    deduped = []
    for item in outputs:
        normalized = " ".join(item.strip().split())
        if normalized and normalized not in deduped:
            deduped.append(normalized)
    return deduped


def _sequence_signature(sequence: List[str]) -> str:
    return " -> ".join(sequence)


def _token_overlap_score(left: str, right: str) -> float:
    left_tokens = set(canonicalize_action_string(left).split())
    right_tokens = set(canonicalize_action_string(right).split())
    if not left_tokens or not right_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / len(left_tokens | right_tokens)


def _cosine_similarity(left: List[float], right: List[float]) -> float:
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


def _semantic_similarity_scores(query: str, docs: List[str], llm: Optional[OpenAILLM]) -> List[float]:
    if not docs:
        return []
    if llm is None or not llm.has_embeddings():
        return [_token_overlap_score(query, doc) for doc in docs]
    vectors = llm.embed_texts([query] + docs)
    if not vectors or len(vectors) != len(docs) + 1 or not vectors[0]:
        return [_token_overlap_score(query, doc) for doc in docs]
    query_vector = vectors[0]
    return [_cosine_similarity(query_vector, vector or []) for vector in vectors[1:]]


def _state_overlap_score(left_states: List[str], right_states: List[str]) -> float:
    left = set(left_states or [])
    right = set(right_states or [])
    if not left or not right:
        return 0.0
    return len(left & right) / max(1, len(left | right))


def _generic_semantic_tags(
    env_name: str,
    task_type: str,
    task_subtype: str,
    action_signature: List[str],
    arg_candidates: Dict[str, List[str]],
) -> List[str]:
    tags = {env_name, task_type}
    if task_subtype:
        tags.add(task_subtype)
    for action_type in action_signature:
        tags.add(action_type)
    for key in (arg_candidates or {}).keys():
        tags.add(str(key))
    return sorted(tag for tag in tags if tag)


def _generic_state_predicates(env_name: str, action_signature: List[str]) -> tuple[List[str], List[str]]:
    actions = list(action_signature)
    prestates = []
    poststates = []
    if env_name == "webshop":
        if "search" in actions:
            prestates.append("stage=search")
            poststates.append("stage=result")
        if "click_product" in actions:
            prestates.append("stage=result")
            poststates.append("stage=detail")
        if any(action in actions for action in ["select_size", "select_color"]):
            prestates.append("variant_sensitive")
            poststates.append("variant_progress")
        if "inspect" in actions:
            prestates.append("evidence_needed")
            poststates.append("evidence_progress")
        if "buy" in actions:
            prestates.append("buy_candidate")
            poststates.append("goal_completed")
    else:
        if any(action in actions for action in ["go_to", "teleport"]):
            prestates.append("navigation_needed")
            poststates.append("location_progress")
        if any(action in actions for action in ["take", "pick_up"]):
            prestates.append("target_located")
            poststates.append("holding_target")
        if any(action in actions for action in ["focus", "look_at", "examine", "read"]):
            prestates.append("target_visible")
            poststates.append("target_observed")
        if "move" in actions:
            prestates.append("holding_target")
            poststates.append("target_placed")
        if any(action in actions for action in ["heat", "cool", "clean", "activate", "use", "connect", "pour", "mix"]):
            prestates.append("tool_ready")
            poststates.append("process_progress")
        if any(action in actions for action in ["wait", "wait1"]):
            prestates.append("process_started")
            poststates.append("time_progress")
    return sorted(set(prestates)), sorted(set(poststates))


def _generic_skill_text(env_name: str, task_type: str, task_subtype: str, action_signature: List[str]) -> tuple[str, str, str, str]:
    label = task_subtype or task_type or env_name
    label_text = label.replace("_", " ").title()
    sequence_text = _sequence_signature(action_signature) if action_signature else "no actions"
    if env_name == "webshop":
        title = f"{label_text} Stage Skill"
        principle = f"Advance the shopping task using stage-appropriate actions: {sequence_text}."
        when_to_apply = "Use this when the current page state and constraints match the skill."
        description = "Execute a reusable shopping segment grounded in the current page state."
    elif env_name == "alfworld":
        title = f"{label_text} Procedure"
        principle = f"Advance the task through the reusable action sequence: {sequence_text}."
        when_to_apply = "Use this when the current object, receptacle, and holding state align with the skill."
        description = "Execute a reusable embodied manipulation segment."
    else:
        title = f"{label_text} Procedure"
        principle = f"Advance the scientific task through the reusable action sequence: {sequence_text}."
        when_to_apply = "Use this when the current room, observed objects, and experiment state align with the skill."
        description = "Execute a reusable scientific interaction segment."
    return title, principle, when_to_apply, description


def _phase_for_action_type(env_name: str, action_type: str) -> str:
    if env_name == "alfworld":
        if action_type in {"go_to", "open"}:
            return "locate"
        if action_type == "take":
            return "acquire"
        if action_type in {"use", "heat", "cool", "clean"}:
            return "process"
        if action_type == "move":
            return "deliver"
        if action_type in {"look", "inventory", "examine"}:
            return "observe"
    if env_name == "scienceworld":
        if action_type in {"teleport", "look_around"}:
            return "locate"
        if action_type in {"focus", "pick_up"}:
            return "acquire"
        if action_type in {"open", "activate", "deactivate", "connect", "disconnect", "use", "pour", "mix"}:
            return "process"
        if action_type == "move":
            return "deliver"
        if action_type in {"look_at", "examine", "read"}:
            return "observe"
        if action_type in {"wait", "wait1"}:
            return "wait"
    return "mixed"


def _collect_phase_chunks(env_name: str, action_types: List[str], normalized_signature: List[str]) -> List[Tuple[Tuple[str, ...], Tuple[str, ...]]]:
    chunks: List[Tuple[Tuple[str, ...], Tuple[str, ...]]] = []
    current_types: List[str] = []
    current_norm: List[str] = []
    current_phase = ""
    for action_type, normalized_action in zip(action_types, normalized_signature):
        phase = _phase_for_action_type(env_name, action_type)
        if phase == "mixed":
            if current_types:
                chunks.append((tuple(current_types), tuple(current_norm)))
                current_types = []
                current_norm = []
                current_phase = ""
            continue
        if current_phase and phase != current_phase and current_types:
            chunks.append((tuple(current_types), tuple(current_norm)))
            current_types = []
            current_norm = []
        current_phase = phase
        current_types.append(action_type)
        current_norm.append(normalized_action)
    if current_types:
        chunks.append((tuple(current_types), tuple(current_norm)))
    return chunks


def _heuristic_skill_metadata(task_type: str, action_signature: List[str], support: int, examples: List[str], arg_candidates: Dict[str, List[str]]) -> Skill:
    tags = _generic_semantic_tags("alfworld", task_type, "", action_signature, arg_candidates)
    prestates, poststates = _generic_state_predicates("alfworld", action_signature)
    title, principle, when_to_apply, description = _generic_skill_text("alfworld", task_type, "", action_signature)
    failure_modes = ["Execution loops without producing a new object or location state."]
    name = f"{task_type.replace('_', ' ').title()} Pattern {support}"
    return Skill(
        skill_id="",
        env_name="alfworld",
        task_type=task_type,
        name=name,
        title=title,
        principle=principle,
        when_to_apply=when_to_apply,
        constraint_tags=tags,
        prestates=prestates,
        poststates=poststates,
        action_examples=[],
        description=description,
        core_ops=[],
        failure_modes=failure_modes,
        examples=examples[:3],
        support=support,
        action_signature=action_signature,
        arg_candidates=arg_candidates,
    )


def _sequence_quality(normalized_signature: List[str]) -> int:
    score = 0
    for index, normalized_action in enumerate(normalized_signature):
        score += normalized_action.count("{")
        if any(
            token in normalized_action
            for token in [
                "object={target_object}",
                "destination={target_receptacle}",
                "tool={heat_tool}",
                "tool={cool_tool}",
                "tool={clean_tool}",
            ]
        ):
            score += 2
        if "source={target_receptacle}" in normalized_action:
            score -= 6
        if index == 0 and "location={target_receptacle}" in normalized_action:
            score -= 5
        if any(prefix in normalized_action for prefix in ["heat|object=", "cool|object=", "clean|object=", "move|destination=", "take|object="]) and "{target_object}" not in normalized_action:
            score -= 3
    return score


def _match_signature_occurrences(action_types: List[str], signature: List[str]) -> List[int]:
    if not signature or len(action_types) < len(signature):
        return []
    matches = []
    for start in range(0, len(action_types) - len(signature) + 1):
        if action_types[start:start + len(signature)] == list(signature):
            matches.append(start)
    return matches


def _infer_skill_transition_edges(
    skills: List[Skill],
    success_sequences_by_group: Dict[Tuple[str, str], List[Dict]],
    max_follow: int = 3,
    max_compatible: int = 4,
) -> List[Dict]:
    edge_counts = defaultdict(Counter)
    group_to_skills = defaultdict(list)
    for skill in skills:
        group_to_skills[(skill.task_type, skill.task_subtype or skill.task_type)].append(skill)

    for group_key, group_skills in group_to_skills.items():
        sequences = success_sequences_by_group.get(group_key, [])
        if not sequences:
            continue
        for sequence in sequences:
            action_types = sequence.get("action_types", [])
            if not action_types:
                continue
            occurrences = []
            for skill in group_skills:
                starts = _match_signature_occurrences(action_types, skill.action_signature)
                if starts:
                    first_start = starts[0]
                    occurrences.append((first_start, first_start + len(skill.action_signature), skill.skill_id))
            if not occurrences:
                continue
            occurrences.sort()
            present_skill_ids = [skill_id for _, _, skill_id in occurrences]
            for left_idx, (_, left_end, left_skill_id) in enumerate(occurrences):
                seen_follow = set()
                for right_start, _, right_skill_id in occurrences[left_idx + 1:]:
                    if right_skill_id == left_skill_id:
                        continue
                    edge_counts[(left_skill_id, "compatible_with")][right_skill_id] += 1
                    if right_start >= left_end and right_skill_id not in seen_follow:
                        edge_counts[(left_skill_id, "can_follow")][right_skill_id] += 1
                        seen_follow.add(right_skill_id)
                for other_skill_id in set(present_skill_ids):
                    if other_skill_id != left_skill_id:
                        edge_counts[(left_skill_id, "compatible_with")][other_skill_id] += 1

    edge_specs = []
    for (src_skill_id, edge_type), counter in edge_counts.items():
        limit = max_follow if edge_type == "can_follow" else max_compatible
        total = max(1, sum(counter.values()))
        for dst_skill_id, count in counter.most_common(limit):
            confidence = count / total
            if edge_type == "can_follow" and count < 1:
                continue
            if edge_type == "compatible_with" and count < 2:
                continue
            edge_specs.append(
                {
                    "source": src_skill_id,
                    "target": dst_skill_id,
                    "edge_type": edge_type,
                    "confidence": round(confidence, 4),
                    "count": int(count),
                }
            )
    return edge_specs


def _atomic_action_state_predicates(env_name: str, action_type: str) -> tuple[List[str], List[str]]:
    return _generic_state_predicates(env_name, [action_type])


def _accumulate_edge_spec(
    edge_map: Dict[Tuple[str, str, str], Dict],
    source: str,
    target: str,
    edge_type: str,
    confidence: float,
    count: int,
) -> None:
    if not source or not target or source == target:
        return
    key = (source, target, edge_type)
    payload = edge_map.setdefault(
        key,
        {"source": source, "target": target, "edge_type": edge_type, "confidence": 0.0, "count": 0},
    )
    payload["count"] += int(count)
    payload["confidence"] = max(float(payload["confidence"]), float(confidence))


def _infer_node_support_recovery_edges(
    skills: List[Skill],
    atomic_ops: List[AtomicOp],
) -> List[Dict]:
    edge_map: Dict[Tuple[str, str, str], Dict] = {}
    atomic_meta = {atomic_op.op_id: {"action_type": atomic_op.action_type} for atomic_op in atomic_ops}

    for skill in skills:
        for op_id in skill.support_ops:
            if op_id in atomic_meta:
                _accumulate_edge_spec(edge_map, op_id, skill.skill_id, "supports", 1.0, max(1, skill.support))
                _accumulate_edge_spec(edge_map, skill.skill_id, op_id, "supports", 1.0, max(1, skill.support))
        for recovery_id in skill.recovery_ops:
            if recovery_id in atomic_meta or any(other.skill_id == recovery_id for other in skills):
                _accumulate_edge_spec(edge_map, skill.skill_id, recovery_id, "recovers_with", 1.0, max(1, skill.support))
                for core_id in skill.core_ops:
                    if core_id in atomic_meta:
                        _accumulate_edge_spec(edge_map, core_id, recovery_id, "recovers_with", 0.6, max(1, skill.support // 2 or 1))

    return list(edge_map.values())


def _infer_failure_recovery_edges(
    env_name: str,
    failure_trajectories: List[TrajectoryRecord],
    normalized_to_op_id: Dict[str, str],
    atomic_to_skills: Dict[str, List[str]],
    normalize_action_key: Optional[Callable[[str], str]] = None,
) -> List[Dict]:
    edge_map: Dict[Tuple[str, str, str], Dict] = {}

    for trajectory in failure_trajectories or []:
        task_context = {}
        if env_name == "alfworld":
            task_context = parse_alfworld_goal(trajectory.task_description)
            parser = lambda action: parse_alfworld_action(action, task_context=task_context)
        elif env_name == "scienceworld":
            task_context = parse_scienceworld_goal(trajectory.task_description)
            parser = lambda action: parse_scienceworld_action(action, task_context=task_context)
        else:
            task_context = parse_webshop_goal(trajectory.task_description)
            parser = lambda action: parse_webshop_action(action, task_context=task_context)

        normalized_actions: List[str] = []
        for step in trajectory.steps:
            action = step.get("action", "")
            if not action:
                continue
            try:
                atomic = parser(action)
            except Exception:
                continue
            normalized = getattr(atomic, "normalized_action", "")
            if normalize_action_key:
                try:
                    normalized = normalize_action_key(atomic, trajectory, len(normalized_actions), len(trajectory.steps))
                except TypeError:
                    normalized = normalize_action_key(normalized)
            if normalized:
                normalized_actions.append(normalized)

        for index in range(1, len(normalized_actions) - 1):
            prev_action = normalized_actions[index - 1]
            current_action = normalized_actions[index]
            next_action = normalized_actions[index + 1]
            if current_action != prev_action:
                continue
            if next_action == current_action:
                continue
            src_op = normalized_to_op_id.get(current_action)
            dst_op = normalized_to_op_id.get(next_action)
            if src_op and dst_op:
                _accumulate_edge_spec(edge_map, src_op, dst_op, "recovers_with", 0.7, 1)
                for source_skill in atomic_to_skills.get(src_op, []):
                    for target_skill in atomic_to_skills.get(dst_op, []):
                        if source_skill != target_skill:
                            _accumulate_edge_spec(edge_map, source_skill, target_skill, "recovers_with", 0.5, 1)

    return list(edge_map.values())


def _infer_atomic_transition_edges(
    success_sequences_by_group: Dict[Tuple[str, str], List[Dict]],
    normalized_to_op_id: Dict[str, str],
    max_follow: int = 2,
    min_count: int = 2,
    min_confidence: float = 0.2,
) -> List[Dict]:
    edge_counts = defaultdict(Counter)
    for sequences in success_sequences_by_group.values():
        for sequence in sequences:
            normalized_actions = sequence.get("normalized", []) or []
            for index in range(len(normalized_actions) - 1):
                src = normalized_to_op_id.get(normalized_actions[index])
                dst = normalized_to_op_id.get(normalized_actions[index + 1])
                if src and dst and src != dst:
                    edge_counts[src][dst] += 1
    edge_specs = []
    for src, counter in edge_counts.items():
        total = max(1, sum(counter.values()))
        for dst, count in counter.most_common(max_follow):
            confidence = count / total
            if count < min_count or confidence < min_confidence:
                continue
            edge_specs.append(
                {
                    "source": src,
                    "target": dst,
                    "edge_type": "can_follow",
                    "confidence": round(confidence, 4),
                    "count": int(count),
                }
            )
    return edge_specs


def _infer_support_edges_from_success_sequences(
    env_name: str,
    skills: List[Skill],
    success_sequences_by_group: Dict[Tuple[str, str], List[Dict]],
    normalized_to_op_id: Dict[str, str],
    atomic_registry: Dict[str, AtomicOp],
    window: int = 1,
    min_count: int = 2,
    min_confidence: float = 0.45,
    max_support_per_skill: int = 4,
) -> List[Dict]:
    edge_stats: Dict[Tuple[str, str], Dict[str, float]] = defaultdict(lambda: {"count": 0, "confidence_sum": 0.0})
    group_to_skills = defaultdict(list)
    for skill in skills:
        group_to_skills[(skill.task_type, skill.task_subtype or skill.task_type)].append(skill)

    for group_key, group_skills in group_to_skills.items():
        sequences = success_sequences_by_group.get(group_key, [])
        if not sequences:
            continue
        for sequence in sequences:
            action_types = sequence.get("action_types", []) or []
            normalized_actions = sequence.get("normalized", []) or []
            if not action_types or not normalized_actions:
                continue
            for skill in group_skills:
                starts = _match_signature_occurrences(action_types, skill.action_signature)
                if not starts:
                    continue
                for start in starts:
                    end = start + len(skill.action_signature)
                    before_indices = range(max(0, start - window), start)
                    after_indices = range(end, min(len(normalized_actions), end + window))
                    for index in list(before_indices) + list(after_indices):
                        normalized_action = normalized_actions[index]
                        if normalized_action in skill.core_ops:
                            continue
                        op_id = normalized_to_op_id.get(normalized_action)
                        atomic = atomic_registry.get(normalized_action)
                        if not op_id or not atomic:
                            continue
                        atomic_pre, atomic_post = _atomic_action_state_predicates(env_name, atomic.action_type)
                        score_before = _state_overlap_score(atomic_post, skill.prestates)
                        score_after = _state_overlap_score(skill.poststates, atomic_pre)
                        lexical = _token_overlap_score(" ".join(skill.examples[:2] + skill.failure_modes[:2]), normalized_action)
                        if score_before <= 0.0 and score_after <= 0.0 and lexical < 0.3:
                            continue
                        confidence = max(score_before, score_after, lexical)
                        edge_stats[(op_id, skill.skill_id)]["count"] += 1
                        edge_stats[(op_id, skill.skill_id)]["confidence_sum"] += confidence
    edge_map: Dict[Tuple[str, str, str], Dict] = {}
    per_skill = defaultdict(list)
    for (op_id, skill_id), stats in edge_stats.items():
        avg_confidence = stats["confidence_sum"] / max(1, stats["count"])
        if stats["count"] < min_count or avg_confidence < min_confidence:
            continue
        per_skill[skill_id].append((avg_confidence, int(stats["count"]), op_id))
    for skill_id, items in per_skill.items():
        items.sort(key=lambda item: (-item[0], -item[1], item[2]))
        for avg_confidence, count, op_id in items[:max_support_per_skill]:
            _accumulate_edge_spec(edge_map, op_id, skill_id, "supports", avg_confidence, count)
            _accumulate_edge_spec(edge_map, skill_id, op_id, "supports", avg_confidence, count)
    return list(edge_map.values())


def _ordered_text_segments(parts: List[str]) -> List[str]:
    outputs: List[str] = []
    seen = set()
    for part in parts:
        text = " ".join(str(part or "").split()).strip()
        if not text or text in seen:
            continue
        seen.add(text)
        outputs.append(text)
    return outputs


def _flatten_text_values(value) -> List[str]:
    if isinstance(value, dict):
        outputs: List[str] = []
        for key, nested in value.items():
            outputs.append(str(key))
            outputs.extend(_flatten_text_values(nested))
        return outputs
    if isinstance(value, (list, tuple, set)):
        return [str(item) for item in list(value)[:8] if item]
    if value:
        return [str(value)]
    return []


def _skill_recovery_document(skill: Skill) -> str:
    arg_texts: List[str] = []
    for key, values in (skill.arg_candidates or {}).items():
        arg_texts.append(str(key))
        arg_texts.extend(_flatten_text_values(values))
    return " ".join(
        _ordered_text_segments(
            [
                skill.name,
                skill.title,
                skill.principle,
                skill.when_to_apply,
                skill.description,
                skill.page_stage,
                " ".join(skill.constraint_tags or []),
                " ".join(skill.prestates or []),
                " ".join(skill.poststates or []),
                " ".join(skill.failure_modes or []),
                " ".join(skill.action_signature or []),
                " ".join(skill.action_examples or []),
                " ".join(skill.query_examples or []),
                " ".join(skill.examples[:3] or []),
                " ".join(arg_texts),
            ]
        )
    )


def _atomic_recovery_document(env_name: str, atomic: AtomicOp) -> str:
    prestates, poststates = _atomic_action_state_predicates(env_name, atomic.action_type)
    return " ".join(
        _ordered_text_segments(
            [
                atomic.action_type,
                atomic.raw_action,
                atomic.normalized_action,
                " ".join(prestates),
                " ".join(poststates),
                " ".join(str(value) for value in (atomic.args or {}).values()),
            ]
        )
    )


def _trajectory_action_parser(env_name: str, trajectory: TrajectoryRecord):
    if env_name == "alfworld":
        task_context = parse_alfworld_goal(trajectory.task_description)
        return lambda action: parse_alfworld_action(action, task_context=task_context)
    if env_name == "scienceworld":
        task_context = parse_scienceworld_goal(trajectory.task_description)
        return lambda action: parse_scienceworld_action(action, task_context=task_context)
    task_context = parse_webshop_goal(trajectory.task_description)
    return lambda action: parse_webshop_action(action, task_context=task_context)


def _trajectory_normalized_actions(env_name: str, trajectory: TrajectoryRecord) -> List[str]:
    parser = _trajectory_action_parser(env_name, trajectory)
    normalized_actions: List[str] = []
    for step in trajectory.steps:
        action = step.get("action", "")
        if not action:
            continue
        try:
            atomic = parser(action)
        except Exception:
            continue
        normalized = getattr(atomic, "normalized_action", "")
        if normalized:
            normalized_actions.append(normalized)
    return normalized_actions


def _trajectory_normalized_actions_with_key(
    env_name: str,
    trajectory: TrajectoryRecord,
    normalize_action_key: Optional[Callable[[str], str]] = None,
) -> List[str]:
    if not normalize_action_key:
        return _trajectory_normalized_actions(env_name, trajectory)
    parser = _trajectory_action_parser(env_name, trajectory)
    normalized_actions: List[str] = []
    total_steps = len(trajectory.steps)
    for step_index, step in enumerate(trajectory.steps):
        action = step.get("action", "")
        if not action:
            continue
        try:
            atomic = parser(action)
            normalized = normalize_action_key(atomic, trajectory, step_index, total_steps)
        except TypeError:
            parsed = parser(action)
            normalized = normalize_action_key(getattr(parsed, "normalized_action", ""))
        except Exception:
            continue
        if normalized:
            normalized_actions.append(normalized)
    return normalized_actions


def _repeated_failure_sources(normalized_actions: List[str]) -> List[str]:
    sources: List[str] = []
    for index in range(1, len(normalized_actions)):
        if normalized_actions[index] == normalized_actions[index - 1] and normalized_actions[index] not in sources:
            sources.append(normalized_actions[index])
    if not sources and normalized_actions:
        sources.append(normalized_actions[-1])
    return sources


def _hint_source_target_queries(hint, task_description: str) -> Tuple[str, str]:
    if isinstance(hint, dict):
        bad_action = str(hint.get("bad_action", "") or "").strip()
        trigger = str(hint.get("trigger_condition", "") or "").strip()
        source_query = bad_action or trigger
        target_query = " ".join(_ordered_text_segments([trigger, task_description]))
        return source_query, target_query
    text = str(hint or "").strip()
    return text, " ".join(_ordered_text_segments([text, task_description]))


def _recovery_state_score(source_node: Dict, target_node: Dict) -> float:
    source_pre = source_node.get("prestates", []) or []
    source_post = source_node.get("poststates", []) or []
    target_pre = target_node.get("prestates", []) or []
    target_post = target_node.get("poststates", []) or []
    can_start_after_source = _state_overlap_score(source_post, target_pre)
    can_restore_source_need = _state_overlap_score(target_post, source_pre)
    target_progress = 0.0
    if set(target_post) - set(source_post):
        target_progress = 0.08
    return min(1.0, max(can_start_after_source, can_restore_source_need) + target_progress)


def _group_recovery_nodes(
    env_name: str,
    group_skills: List[Skill],
    normalized_to_op_id: Dict[str, str],
    atomic_registry: Dict[str, AtomicOp],
) -> List[Dict]:
    group_atomic_ids = set()
    for skill in group_skills:
        group_atomic_ids.update(skill.core_ops or [])
        group_atomic_ids.update(skill.support_ops or [])
        group_atomic_ids.update(skill.recovery_ops or [])

    nodes: List[Dict] = []
    for skill in group_skills:
        nodes.append(
            {
                "id": skill.skill_id,
                "node_type": "skill",
                "doc": _skill_recovery_document(skill),
                "prestates": list(skill.prestates or []),
                "poststates": list(skill.poststates or []),
                "action_type": " ".join(skill.action_signature or []),
                "support": int(skill.support or 0),
            }
        )
    for normalized_action, atomic in atomic_registry.items():
        op_id = normalized_to_op_id.get(normalized_action)
        if not op_id or op_id not in group_atomic_ids:
            continue
        prestates, poststates = _atomic_action_state_predicates(env_name, atomic.action_type)
        nodes.append(
            {
                "id": op_id,
                "node_type": "atomic",
                "doc": _atomic_recovery_document(env_name, atomic),
                "prestates": prestates,
                "poststates": poststates,
                "action_type": atomic.action_type,
                "support": int(atomic.support or 0),
            }
        )
    return nodes


def _rank_recovery_prefilter(
    query: str,
    source_nodes: List[Dict],
    candidate_nodes: List[Dict],
    min_structural_similarity: float,
    top_k: int,
) -> List[Tuple[float, float, float, Dict]]:
    ranked: List[Tuple[float, float, float, Dict]] = []
    for node in candidate_nodes:
        if any(source["id"] == node["id"] for source in source_nodes):
            continue
        lexical = _token_overlap_score(query, node["doc"])
        state = max((_recovery_state_score(source, node) for source in source_nodes), default=0.0)
        support_bonus = min(0.08, math.log1p(max(0, int(node.get("support", 0)))) / 80.0)
        score = lexical + 0.65 * state + support_bonus
        if lexical <= 0.0 and state < min_structural_similarity:
            continue
        ranked.append((score, lexical, state, node))
    ranked.sort(key=lambda item: (-item[0], -int(item[3].get("support", 0)), item[3]["id"]))
    return ranked[:top_k]


def _rank_source_nodes(
    source_query: str,
    source_actions: List[str],
    group_nodes: List[Dict],
    normalized_to_op_id: Dict[str, str],
    atomic_to_skills: Dict[str, List[str]],
    max_source_candidates: int,
) -> List[Dict]:
    node_by_id = {node["id"]: node for node in group_nodes}
    selected: List[Dict] = []
    seen = set()
    for source_action in source_actions:
        op_id = normalized_to_op_id.get(source_action)
        if op_id and op_id in node_by_id and op_id not in seen:
            selected.append(node_by_id[op_id])
            seen.add(op_id)
        for skill_id in atomic_to_skills.get(op_id, []) if op_id else []:
            if skill_id in node_by_id and skill_id not in seen:
                selected.append(node_by_id[skill_id])
                seen.add(skill_id)
        if len(selected) >= max_source_candidates:
            return selected[:max_source_candidates]

    if source_query:
        ranked = []
        for node in group_nodes:
            score = _token_overlap_score(source_query, node["doc"])
            if score > 0.0:
                ranked.append((score, int(node.get("support", 0)), node))
        ranked.sort(key=lambda item: (-item[0], -item[1], item[2]["id"]))
        for _, _, node in ranked:
            if node["id"] in seen:
                continue
            selected.append(node)
            seen.add(node["id"])
            if len(selected) >= max_source_candidates:
                break
    return selected[:max_source_candidates]


def _prune_recovery_edge_specs(edge_map: Dict[Tuple[str, str, str], Dict], max_out_edges: int) -> List[Dict]:
    per_source: Dict[str, List[Dict]] = defaultdict(list)
    for edge in edge_map.values():
        per_source[edge["source"]].append(edge)
    outputs: List[Dict] = []
    for edges in per_source.values():
        edges.sort(key=lambda item: (-float(item.get("confidence", 0.0)), -int(item.get("count", 0)), item["target"]))
        outputs.extend(edges[:max_out_edges])
    return outputs


def _infer_failure_semantic_recovery_edges(
    env_name: str,
    failure_trajectories: List[TrajectoryRecord],
    normalized_to_op_id: Dict[str, str],
    atomic_to_skills: Dict[str, List[str]],
    atomic_registry: Dict[str, AtomicOp],
    skills: List[Skill],
    llm: Optional[OpenAILLM] = None,
    normalize_action_key: Optional[Callable[[str], str]] = None,
    max_targets: int = 2,
    min_semantic_similarity: float = 0.22,
    min_structural_similarity: float = 0.16,
    lexical_prefilter_topk: int = 8,
    max_source_candidates: int = 2,
    max_events_per_group: int = 18,
    max_out_edges_per_source: int = 4,
    min_final_confidence: float = 0.12,
) -> List[Dict]:
    edge_map: Dict[Tuple[str, str, str], Dict] = {}
    skills_by_group = defaultdict(list)
    for skill in skills:
        skills_by_group[(skill.task_type, skill.task_subtype or skill.task_type)].append(skill)

    nodes_by_group = {
        group_key: _group_recovery_nodes(env_name, group_skills, normalized_to_op_id, atomic_registry)
        for group_key, group_skills in skills_by_group.items()
    }

    event_counts: Dict[Tuple[Tuple[str, str], Tuple[str, ...], str, str], int] = Counter()
    for trajectory in failure_trajectories or []:
        group_key = _trajectory_group_key(env_name, trajectory)
        if group_key not in nodes_by_group:
            continue
        normalized_actions = _trajectory_normalized_actions_with_key(env_name, trajectory, normalize_action_key)
        source_actions = _repeated_failure_sources(normalized_actions)
        for hint in trajectory.metadata.get("failure_hints", []) or []:
            source_query, target_query = _hint_source_target_queries(hint, trajectory.task_description)
            if not source_query and not target_query:
                continue
            source_key = tuple(source_actions[:3])
            event_counts[(group_key, source_key, source_query, target_query)] += 1
        if source_actions and not trajectory.metadata.get("failure_hints", []):
            source_action = source_actions[0]
            source_query = f"repeated failed action {source_action}"
            target_query = " ".join(_ordered_text_segments([trajectory.task_description, f"recover after {source_action}"]))
            event_counts[(group_key, tuple(source_actions[:3]), source_query, target_query)] += 1

    events_by_group: Dict[Tuple[str, str], List[Tuple[int, Tuple[str, ...], str, str]]] = defaultdict(list)
    for (group_key, source_key, source_query, target_query), count in event_counts.items():
        events_by_group[group_key].append((count, source_key, source_query, target_query))

    for group_key, events in events_by_group.items():
        group_nodes = nodes_by_group.get(group_key, [])
        if not group_nodes:
            continue
        events.sort(key=lambda item: (-item[0], -len(item[3]), item[2]))
        for count, source_key, source_query, target_query in events[:max_events_per_group]:
            source_nodes = _rank_source_nodes(
                source_query,
                list(source_key),
                group_nodes,
                normalized_to_op_id,
                atomic_to_skills,
                max_source_candidates=max_source_candidates,
            )
            if not source_nodes:
                continue
            prefiltered = _rank_recovery_prefilter(
                target_query,
                source_nodes,
                group_nodes,
                min_structural_similarity=min_structural_similarity,
                top_k=lexical_prefilter_topk,
            )
            if not prefiltered:
                continue
            semantic_scores = _semantic_similarity_scores(target_query, [item[3]["doc"] for item in prefiltered], llm)
            ranked_targets = []
            for (_, lexical, state, target_node), semantic in zip(prefiltered, semantic_scores):
                final_score = 0.55 * semantic + 0.25 * lexical + 0.20 * state
                if semantic < min_semantic_similarity and state < min_structural_similarity:
                    continue
                if semantic <= 0.0 and lexical <= 0.0 and state < 0.3:
                    continue
                if state >= 0.3:
                    final_score = max(final_score, 0.35 * state)
                if final_score < min_final_confidence:
                    continue
                ranked_targets.append((final_score, target_node))
            ranked_targets.sort(key=lambda item: (-item[0], item[1]["id"]))
            for score, target_node in ranked_targets[:max_targets]:
                for source_node in source_nodes:
                    if source_node["id"] == target_node["id"]:
                        continue
                    _accumulate_edge_spec(
                        edge_map,
                        source_node["id"],
                        target_node["id"],
                        "recovers_with",
                        max(0.0, min(1.0, score)),
                        max(1, count),
                    )

    return _prune_recovery_edge_specs(edge_map, max_out_edges=max_out_edges_per_source)


def _try_llm_refine_skill(skill: Skill, llm: OpenAILLM = None) -> Skill:
    if llm is None:
        return skill
    prompt = (
        "You are given an ALFWorld compositional skill discovered from action sequences.\n"
        "Rewrite it into a concise structured skill with a short name, one-paragraph description, "
        "and 1-2 failure modes.\n"
        "Return JSON with keys: name, description, failure_modes.\n\n"
        f"Task type: {skill.task_type}\n"
        f"Action signature: {skill.action_signature}\n"
        f"Argument candidates: {skill.arg_candidates}\n"
        f"Examples: {skill.examples}\n"
    )
    try:
        response = llm.chat([{"role": "user", "content": prompt}], temperature=0.1, max_tokens=400)
        start = response.find("{")
        end = response.rfind("}") + 1
        if start >= 0 and end > start:
            payload = json.loads(response[start:end])
            skill.name = payload.get("name", skill.name)
            skill.description = payload.get("description", skill.description)
            skill.failure_modes = payload.get("failure_modes", skill.failure_modes)
    except Exception:
        pass
    return skill


def _trajectory_group_key(env_name: str, trajectory: TrajectoryRecord) -> Tuple[str, str]:
    if env_name == "scienceworld":
        subtype = trajectory.metadata.get("task_subtype", "") or infer_scienceworld_task_subtype(trajectory.task_description)
        return trajectory.task_type, subtype or trajectory.task_type
    return trajectory.task_type, trajectory.task_type


def _failure_recovery_counters(
    env_name: str,
    failure_trajectories: List[TrajectoryRecord],
    normalize_action_key: Optional[Callable[[str], str]] = None,
) -> Dict[Tuple[str, str], Dict[str, Counter]]:
    grouped = defaultdict(lambda: defaultdict(Counter))
    for trajectory in failure_trajectories or []:
        group_key = _trajectory_group_key(env_name, trajectory)
        if env_name == "alfworld":
            task_context = parse_alfworld_goal(trajectory.task_description)
            parser = lambda action: parse_alfworld_action(action, task_context=task_context)
        elif env_name == "scienceworld":
            task_context = parse_scienceworld_goal(trajectory.task_description)
            parser = lambda action: parse_scienceworld_action(action, task_context=task_context)
        else:
            task_context = parse_webshop_goal(trajectory.task_description)
            parser = lambda action: parse_webshop_action(action, task_context=task_context)

        normalized_actions: List[str] = []
        for step in trajectory.steps:
            action = step.get("action", "")
            if not action:
                continue
            try:
                atomic = parser(action)
            except Exception:
                continue
            normalized = getattr(atomic, "normalized_action", "")
            if normalize_action_key:
                try:
                    normalized = normalize_action_key(atomic, trajectory, len(normalized_actions), len(trajectory.steps))
                except TypeError:
                    normalized = normalize_action_key(normalized)
            if normalized:
                normalized_actions.append(normalized)

        for index in range(1, len(normalized_actions) - 1):
            prev_action = normalized_actions[index - 1]
            current_action = normalized_actions[index]
            next_action = normalized_actions[index + 1]
            if current_action != prev_action or next_action == current_action:
                continue
            grouped[group_key][current_action][next_action] += 1
    return grouped


def _derive_support_ops_from_success(
    env_name: str,
    normalized_signature: List[str],
    atomic_registry: Dict[str, AtomicOp],
) -> List[str]:
    support_ops: List[str] = []
    for index, dst_action in enumerate(normalized_signature):
        atomic = atomic_registry.get(dst_action)
        if not atomic:
            continue
        dst_prestates = set(_atomic_action_state_predicates(env_name, atomic.action_type)[0])
        if not dst_prestates:
            continue
        for src_action in normalized_signature[:index]:
            src_atomic = atomic_registry.get(src_action)
            if not src_atomic:
                continue
            src_poststates = set(_atomic_action_state_predicates(env_name, src_atomic.action_type)[1])
            if src_poststates & dst_prestates and src_action not in support_ops:
                support_ops.append(src_action)
    return support_ops


def _derive_recovery_ops_from_failures(
    group_key: Tuple[str, str],
    normalized_signature: List[str],
    failure_recovery_map: Dict[Tuple[str, str], Dict[str, Counter]],
    max_recovery_ops: int = 3,
) -> List[str]:
    outputs: List[str] = []
    source_map = failure_recovery_map.get(group_key, {})
    for source_action in normalized_signature:
        action_counter = source_map.get(source_action, Counter())
        if not hasattr(action_counter, "most_common"):
            action_counter = Counter(action_counter or {})
        for target_action, _ in action_counter.most_common(max_recovery_ops):
            if target_action not in outputs and target_action not in normalized_signature:
                outputs.append(target_action)
            if len(outputs) >= max_recovery_ops:
                return outputs
    return outputs


def _select_supported_signatures(
    full_sequence_counter: Counter,
    chunk_counter: Counter,
    segment_counter: Counter,
    min_support: int,
    max_full_skills_per_task: int,
    max_segment_skills_per_task: int,
    chunk_kind: str,
) -> List[Tuple[Tuple[str, ...], int, str]]:
    selected_signatures: List[Tuple[Tuple[str, ...], int, str]] = []
    for signature, support in full_sequence_counter.most_common(max_full_skills_per_task):
        if support < min_support:
            continue
        selected_signatures.append((signature, support, "full"))
    for signature, support in chunk_counter.most_common(max_segment_skills_per_task * 3):
        if support < min_support:
            continue
        if signature in full_sequence_counter:
            continue
        if any(signature == existing[0] for existing in selected_signatures):
            continue
        selected_signatures.append((signature, support, chunk_kind))
        if len([item for item in selected_signatures if item[2] == chunk_kind]) >= max_segment_skills_per_task:
            break
    for signature, support in segment_counter.most_common(max_segment_skills_per_task * 4):
        if support < min_support:
            continue
        if signature in full_sequence_counter:
            continue
        if any(list(signature) == list(existing[0])[: len(signature)] for existing in selected_signatures):
            continue
        selected_signatures.append((signature, support, "segment"))
        if len([item for item in selected_signatures if item[2] == "segment"]) >= max_segment_skills_per_task:
            break
    return selected_signatures


def _representative_signature_sequence(
    signature: Tuple[str, ...],
    skill_kind: str,
    chunk_kind: str,
    representative_sequences: Dict,
    representative_chunk_sequences: Dict,
    representative_subsequences: Dict,
) -> List[str]:
    if skill_kind == "full":
        sequence_pool = representative_sequences[signature]
    elif skill_kind == chunk_kind:
        sequence_pool = representative_chunk_sequences[signature]
    else:
        sequence_pool = representative_subsequences[signature]
    return max(sequence_pool, key=_sequence_quality)


def _build_arg_candidates_from_signature(
    normalized_signature: List[str],
    atomic_registry: Dict[str, AtomicOp],
    arg_candidate_counter: Dict,
    limit: int = 6,
) -> Dict[str, List[str]]:
    arg_candidates: Dict[str, List[str]] = {}
    for normalized_action in normalized_signature:
        atomic_op = atomic_registry[normalized_action]
        action_type = atomic_op.action_type
        for arg_key in atomic_op.args.keys():
            arg_candidates.setdefault(arg_key, [])
            ranked_values = [value for value, _ in arg_candidate_counter[action_type][arg_key].most_common(limit)]
            for value in ranked_values:
                if value not in arg_candidates[arg_key]:
                    arg_candidates[arg_key].append(value)
    return arg_candidates


def _attach_skill_execution_structure(
    skill: Skill,
    skill_id: str,
    skill_kind: str,
    normalized_signature: List[str],
    env_name: str,
    group_key: Tuple[str, str],
    atomic_registry: Dict[str, AtomicOp],
    failure_recovery_map: Dict[Tuple[str, str], Dict[str, Counter]],
) -> Skill:
    skill.skill_id = skill_id
    skill.skill_kind = skill_kind
    skill.core_ops = list(normalized_signature)
    skill.action_examples = list(normalized_signature[:6])
    skill.support_ops = _derive_support_ops_from_success(env_name, list(normalized_signature), atomic_registry)
    skill.recovery_ops = _derive_recovery_ops_from_failures(group_key, list(normalized_signature), failure_recovery_map)
    return skill


def _merge_failure_hints(existing_failure_modes: List[str], failure_hints: List[str], limit: int = 4) -> List[str]:
    merged = list(existing_failure_modes) + list(failure_hints[:2])
    deduped: List[str] = []
    for item in merged:
        if item not in deduped:
            deduped.append(item)
    return deduped[:limit]


def _register_synthetic_sequence(
    canonical_templates: List[Tuple[str, Dict[str, str]]],
    make_atomic_op,
    atomic_registry: Dict[str, AtomicOp],
    env_name_override: str = "",
) -> List[str]:
    synthetic_sequence: List[str] = []
    for action_type, args in canonical_templates:
        synthetic_op = make_atomic_op(action_type, args)
        if env_name_override:
            synthetic_op.env_name = env_name_override
        atomic_registry.setdefault(synthetic_op.normalized_action, synthetic_op)
        synthetic_sequence.append(synthetic_op.normalized_action)
    return synthetic_sequence


def _failure_hint_summary(hint, allow_raw: bool = False) -> str:
    if isinstance(hint, dict):
        return " | ".join(part for part in [hint.get("trigger_condition", ""), hint.get("bad_action", "")] if part)
    if allow_raw:
        return str(hint)
    return ""


def _collect_failure_hints_by_key(
    failure_trajectories: List[TrajectoryRecord],
    key_fn: Callable[[TrajectoryRecord], Tuple[str, str] | str],
    allow_raw: bool = False,
):
    failure_hints_by_task = defaultdict(list)
    for trajectory in failure_trajectories:
        group_key = key_fn(trajectory)
        for hint in trajectory.metadata.get("failure_hints", []):
            summary = _failure_hint_summary(hint, allow_raw=allow_raw)
            if summary:
                failure_hints_by_task[group_key].append(summary)
    return failure_hints_by_task


def _finalize_canonical_skill(
    canonical_skill: Skill,
    skill_id: str,
    normalized_signature: List[str],
    env_name: str,
    group_key: Tuple[str, str],
    atomic_registry: Dict[str, AtomicOp],
    failure_recovery_map: Dict[Tuple[str, str], Dict[str, Counter]],
    failure_hints: List[str],
    rename_from: str,
    rename_to: str,
    description_suffix: str,
) -> Skill:
    canonical_skill = _attach_skill_execution_structure(
        skill=canonical_skill,
        skill_id=skill_id,
        skill_kind="canonical",
        normalized_signature=normalized_signature,
        env_name=env_name,
        group_key=group_key,
        atomic_registry=atomic_registry,
        failure_recovery_map=failure_recovery_map,
    )
    canonical_skill.name = canonical_skill.name.replace(rename_from, rename_to)
    canonical_skill.description = canonical_skill.description + description_suffix
    if failure_hints:
        canonical_skill.failure_modes = _merge_failure_hints(canonical_skill.failure_modes, failure_hints)
    return canonical_skill


ALFWORLD_CANONICAL_SKILL_TEMPLATES = {
    "Pick": [
        ("go_to", {"location": "{source_receptacle}"}),
        ("take", {"object": "{target_object}", "source": "{source_receptacle}"}),
        ("go_to", {"location": "{target_receptacle}"}),
        ("move", {"object": "{target_object}", "destination": "{target_receptacle}"}),
    ],
    "Pick2": [
        ("go_to", {"location": "{source_receptacle}"}),
        ("take", {"object": "{target_object}", "source": "{source_receptacle}"}),
        ("go_to", {"location": "{target_receptacle}"}),
        ("move", {"object": "{target_object}", "destination": "{target_receptacle}"}),
        ("go_to", {"location": "{source_receptacle}"}),
        ("take", {"object": "{target_object}", "source": "{source_receptacle}"}),
        ("go_to", {"location": "{target_receptacle}"}),
        ("move", {"object": "{target_object}", "destination": "{target_receptacle}"}),
    ],
    "Look": [
        ("go_to", {"location": "{work_receptacle}"}),
        ("use", {"object": "{toggle_object}"}),
        ("take", {"object": "{target_object}", "source": "{work_receptacle}"}),
    ],
    "Heat": [
        ("go_to", {"location": "{source_receptacle}"}),
        ("take", {"object": "{target_object}", "source": "{source_receptacle}"}),
        ("go_to", {"location": "{heat_tool}"}),
        ("heat", {"object": "{target_object}", "tool": "{heat_tool}"}),
        ("go_to", {"location": "{target_receptacle}"}),
        ("move", {"object": "{target_object}", "destination": "{target_receptacle}"}),
    ],
    "Cool": [
        ("go_to", {"location": "{source_receptacle}"}),
        ("take", {"object": "{target_object}", "source": "{source_receptacle}"}),
        ("go_to", {"location": "{cool_tool}"}),
        ("cool", {"object": "{target_object}", "tool": "{cool_tool}"}),
        ("go_to", {"location": "{target_receptacle}"}),
        ("move", {"object": "{target_object}", "destination": "{target_receptacle}"}),
    ],
    "Clean": [
        ("go_to", {"location": "{source_receptacle}"}),
        ("take", {"object": "{target_object}", "source": "{source_receptacle}"}),
        ("go_to", {"location": "{clean_tool}"}),
        ("clean", {"object": "{target_object}", "tool": "{clean_tool}"}),
        ("go_to", {"location": "{target_receptacle}"}),
        ("move", {"object": "{target_object}", "destination": "{target_receptacle}"}),
    ],
}


def _canonical_skill_templates(task_type: str):
    return ALFWORLD_CANONICAL_SKILL_TEMPLATES.get(task_type, [])


def _make_synthetic_atomic_op(action_type: str, args: Dict[str, str]) -> AtomicOp:
    normalized = "|".join([action_type] + [f"{key}={args[key]}" for key in sorted(args.keys())])
    return AtomicOp(
        op_id=normalized,
        env_name="alfworld",
        action_type=action_type,
        args=args,
        raw_action=normalized,
        normalized_action=normalized,
        placeholders={key: value[1:-1] for key, value in args.items() if value.startswith("{") and value.endswith("}")},
        support=0,
    )


def discover_alfworld_skills(
    successful_trajectories: List[TrajectoryRecord],
    failure_trajectories: List[TrajectoryRecord] = None,
    llm: OpenAILLM = None,
    use_llm_skill_abstraction: bool = True,
    min_support: int = 2,
    max_full_skills_per_task: int = 2,
    max_segment_skills_per_task: int = 4,
):
    failure_trajectories = failure_trajectories or []
    atomic_registry = {}
    skill_list = []
    failure_recovery_map = _failure_recovery_counters("alfworld", failure_trajectories)
    grouped_trajectories = defaultdict(list)
    success_sequences_by_group = defaultdict(list)
    for trajectory in successful_trajectories:
        grouped_trajectories[trajectory.task_type].append(trajectory)
    failure_hints_by_task = _collect_failure_hints_by_key(
        failure_trajectories,
        key_fn=lambda trajectory: trajectory.task_type,
    )

    skill_counter = 0
    for task_type, trajectories in grouped_trajectories.items():
        full_sequence_counter = Counter()
        segment_counter = Counter()
        phase_chunk_counter = Counter()
        sequence_examples = defaultdict(list)
        arg_candidate_counter = defaultdict(lambda: defaultdict(Counter))
        representative_sequences = defaultdict(list)
        representative_subsequences = defaultdict(list)
        representative_phase_chunks = defaultdict(list)
        object_source_counter = defaultdict(Counter)

        for trajectory in trajectories:
            task_context = parse_alfworld_goal(trajectory.task_description)
            atomic_ops = []
            for step in trajectory.steps:
                atomic_op = parse_alfworld_action(step["action"], task_context=task_context)
                atomic_registry.setdefault(atomic_op.normalized_action, atomic_op)
                atomic_ops.append(atomic_op)
                for key, value in atomic_op.args.items():
                    if value.startswith("{") and key in atomic_op.placeholders:
                        continue
                    arg_candidate_counter[atomic_op.action_type][key][value] += 1
            normalized_signature = [atomic_op.normalized_action for atomic_op in atomic_ops if atomic_op.action_type not in {"observe_room"}]
            action_type_signature = [atomic_op.action_type for atomic_op in atomic_ops if atomic_op.action_type not in {"observe_room"}]
            if len(action_type_signature) < 2:
                continue
            success_sequences_by_group[(task_type, task_type)].append(
                {"action_types": action_type_signature, "normalized": normalized_signature}
            )
            signature_tuple = tuple(action_type_signature)
            full_sequence_counter[signature_tuple] += 1
            sequence_examples[signature_tuple].append(trajectory.task_description)
            representative_sequences[signature_tuple].append(normalized_signature)
            for phase_signature, normalized_chunk in _collect_phase_chunks("alfworld", action_type_signature, normalized_signature):
                if not phase_signature:
                    continue
                phase_chunk_counter[phase_signature] += 1
                sequence_examples[phase_signature].append(trajectory.task_description)
                representative_phase_chunks[phase_signature].append(list(normalized_chunk))
            for start in range(0, len(action_type_signature)):
                for length in range(2, min(5, len(action_type_signature) - start) + 1):
                    type_subsequence = tuple(action_type_signature[start:start + length])
                    normalized_subsequence = tuple(normalized_signature[start:start + length])
                    segment_counter[type_subsequence] += 1
                    sequence_examples[type_subsequence].append(trajectory.task_description)
                    representative_subsequences[type_subsequence].append(list(normalized_subsequence))

            target_object = task_context.get("target_object", "")
            for atomic_op in atomic_ops:
                if atomic_op.action_type == "take":
                    obj = atomic_op.args.get("object", "")
                    src = atomic_op.args.get("source", "")
                    if target_object and obj == "{target_object}" and src and not src.startswith("{"):
                        object_source_counter[target_object][src] += 1

        selected_signatures = _select_supported_signatures(
            full_sequence_counter=full_sequence_counter,
            chunk_counter=phase_chunk_counter,
            segment_counter=segment_counter,
            min_support=min_support,
            max_full_skills_per_task=max_full_skills_per_task,
            max_segment_skills_per_task=max_segment_skills_per_task,
            chunk_kind="phase",
        )

        for signature, support, skill_kind in selected_signatures:
            normalized_signature = _representative_signature_sequence(
                signature=signature,
                skill_kind=skill_kind,
                chunk_kind="phase",
                representative_sequences=representative_sequences,
                representative_chunk_sequences=representative_phase_chunks,
                representative_subsequences=representative_subsequences,
            )
            arg_candidates = _build_arg_candidates_from_signature(
                normalized_signature=normalized_signature,
                atomic_registry=atomic_registry,
                arg_candidate_counter=arg_candidate_counter,
            )
            skill = _heuristic_skill_metadata(
                task_type=task_type,
                action_signature=list(signature),
                support=support,
                examples=sequence_examples[signature],
                arg_candidates=arg_candidates,
            )
            skill_counter += 1
            skill = _attach_skill_execution_structure(
                skill=skill,
                skill_id=f"sg_{task_type[:4]}_{skill_counter:03d}",
                skill_kind="segment" if skill_kind == "phase" else skill_kind,
                normalized_signature=normalized_signature,
                env_name="alfworld",
                group_key=(task_type, task_type),
                atomic_registry=atomic_registry,
                failure_recovery_map=failure_recovery_map,
            )
            if failure_hints_by_task[task_type]:
                skill.failure_modes = _merge_failure_hints(skill.failure_modes, failure_hints_by_task[task_type])
            if use_llm_skill_abstraction:
                skill = _try_llm_refine_skill(skill, llm)
            skill_list.append(skill)

        source_candidates = []
        for value, _ in arg_candidate_counter["take"]["source"].most_common(8):
            if value not in source_candidates:
                source_candidates.append(value)
        work_candidates = []
        for value, _ in arg_candidate_counter["go_to"]["location"].most_common(8):
            if value not in work_candidates:
                work_candidates.append(value)
        canonical_templates = _canonical_skill_templates(task_type)
        if canonical_templates:
            synthetic_sequence = _register_synthetic_sequence(
                canonical_templates=canonical_templates,
                make_atomic_op=_make_synthetic_atomic_op,
                atomic_registry=atomic_registry,
            )
            canonical_skill = _heuristic_skill_metadata(
                task_type=task_type,
                action_signature=[action_type for action_type, _ in canonical_templates],
                support=len(trajectories),
                examples=[trajectory.task_description for trajectory in trajectories[:5]],
                arg_candidates={
                    "source": source_candidates,
                    "location": work_candidates,
                    "source_by_object": {
                        key: [value for value, _ in counter.most_common(6)]
                        for key, counter in object_source_counter.items()
                    },
                    "object": [],
                    "destination": [],
                },
            )
            skill_counter += 1
            canonical_skill = _finalize_canonical_skill(
                canonical_skill=canonical_skill,
                skill_id=f"sg_{task_type[:4]}_{skill_counter:03d}",
                normalized_signature=synthetic_sequence,
                env_name="alfworld",
                group_key=(task_type, task_type),
                atomic_registry=atomic_registry,
                failure_recovery_map=failure_recovery_map,
                failure_hints=failure_hints_by_task[task_type],
                rename_from="Pattern",
                rename_to="Canonical Skill",
                description_suffix=" This canonical skill was synthesized from repeated action-type patterns.",
            )
            if use_llm_skill_abstraction:
                canonical_skill = _try_llm_refine_skill(canonical_skill, llm)
            skill_list.insert(0, canonical_skill)

    for synthetic_action in ["look", "inventory"]:
        synthetic_op = _make_synthetic_atomic_op(synthetic_action, {})
        atomic_registry.setdefault(synthetic_op.normalized_action, synthetic_op)

    atomic_ops = []
    atomic_counter = Counter()
    for skill in skill_list:
        for normalized_action in skill.core_ops:
            atomic_counter[normalized_action] += skill.support
    for normalized_action, atomic_op in atomic_registry.items():
        atomic_op.op_id = f"atom_{len(atomic_ops):04d}"
        atomic_op.support = atomic_counter[normalized_action]
        atomic_ops.append(atomic_op)

    normalized_to_op_id = {atomic_op.normalized_action: atomic_op.op_id for atomic_op in atomic_ops}
    for skill in skill_list:
        skill.core_ops = [normalized_to_op_id[normalized_action] for normalized_action in skill.core_ops if normalized_action in normalized_to_op_id]
        skill.support_ops = [normalized_to_op_id[action] for action in skill.support_ops if action in normalized_to_op_id]
        skill.recovery_ops = [normalized_to_op_id[action] for action in skill.recovery_ops if action in normalized_to_op_id]

    edge_specs = _infer_skill_transition_edges(skill_list, success_sequences_by_group)
    edge_specs.extend(_infer_node_support_recovery_edges(skill_list, atomic_ops))
    atomic_to_skills = defaultdict(list)
    for skill in skill_list:
        for op_id in skill.core_ops:
            if op_id not in atomic_to_skills[op_id]:
                atomic_to_skills[op_id].append(skill.skill_id)
    edge_specs.extend(_infer_atomic_transition_edges(success_sequences_by_group, normalized_to_op_id))
    edge_specs.extend(
        _infer_support_edges_from_success_sequences(
            "alfworld",
            skill_list,
            success_sequences_by_group,
            normalized_to_op_id,
            atomic_registry,
        )
    )
    edge_specs.extend(_infer_failure_recovery_edges("alfworld", failure_trajectories, normalized_to_op_id, atomic_to_skills))
    edge_specs.extend(
        _infer_failure_semantic_recovery_edges(
            "alfworld",
            failure_trajectories,
            normalized_to_op_id,
            atomic_to_skills,
            atomic_registry,
            skill_list,
            llm=llm,
        )
    )
    return atomic_ops, skill_list, edge_specs


def _scienceworld_examples_subtype(examples: List[str], fallback: str = "") -> str:
    counts: Dict[str, int] = {}
    for example in examples[:8]:
        subtype = infer_scienceworld_task_subtype(example)
        if subtype:
            counts[subtype] = counts.get(subtype, 0) + 1
    if counts:
        return sorted(counts.items(), key=lambda item: (-item[1], item[0]))[0][0]
    return fallback


def _heuristic_scienceworld_skill_metadata(task_type: str, action_signature: List[str], support: int, examples: List[str], arg_candidates: Dict[str, List[str]]) -> Skill:
    task_subtype = _scienceworld_examples_subtype(examples, fallback=task_type)
    tags = _generic_semantic_tags("scienceworld", task_type, task_subtype, action_signature, arg_candidates)
    prestates, poststates = _generic_state_predicates("scienceworld", action_signature)
    title, principle, when_to_apply, description = _generic_skill_text("scienceworld", task_type, task_subtype, action_signature)
    failure_modes = ["Execution loops without changing the observed experiment state."]

    name = f"{task_type.replace('_', ' ').title()} Pattern {support}"
    return Skill(
        skill_id="",
        env_name="scienceworld",
        task_type=task_type,
        task_subtype=task_subtype,
        name=name,
        title=title,
        principle=principle,
        when_to_apply=when_to_apply,
        constraint_tags=tags,
        prestates=prestates,
        poststates=poststates,
        action_examples=[],
        description=description,
        core_ops=[],
        failure_modes=failure_modes,
        examples=examples[:3],
        support=support,
        action_signature=action_signature,
        arg_candidates=arg_candidates,
    )


def discover_scienceworld_skills(
    successful_trajectories: List[TrajectoryRecord],
    failure_trajectories: List[TrajectoryRecord] = None,
    llm: OpenAILLM = None,
    use_llm_skill_abstraction: bool = True,
    min_support: int = 2,
    max_full_skills_per_task: int = 1,
    max_segment_skills_per_task: int = 2,
):
    failure_trajectories = failure_trajectories or []
    atomic_registry = {}
    skill_list = []
    failure_recovery_map = _failure_recovery_counters("scienceworld", failure_trajectories)
    grouped_trajectories = defaultdict(list)
    success_sequences_by_group = defaultdict(list)
    for trajectory in successful_trajectories:
        task_subtype = infer_scienceworld_task_subtype(trajectory.task_description)
        group_key = (trajectory.task_type, task_subtype or trajectory.task_type)
        grouped_trajectories[group_key].append(trajectory)
    failure_hints_by_task = _collect_failure_hints_by_key(
        failure_trajectories,
        key_fn=lambda trajectory: (
            trajectory.task_type,
            infer_scienceworld_task_subtype(trajectory.task_description) or trajectory.task_type,
        ),
        allow_raw=True,
    )

    skill_counter = 0
    for (task_type, task_subtype), trajectories in grouped_trajectories.items():
        full_sequence_counter = Counter()
        segment_counter = Counter()
        phase_chunk_counter = Counter()
        sequence_examples = defaultdict(list)
        representative_sequences = defaultdict(list)
        representative_subsequences = defaultdict(list)
        representative_phase_chunks = defaultdict(list)
        arg_candidate_counter = defaultdict(lambda: defaultdict(Counter))

        for trajectory in trajectories:
            task_name = trajectory.metadata.get("task_name", "")
            task_context = parse_scienceworld_goal(trajectory.task_description, task_name=task_name)
            discovery_context = dict(task_context)
            if task_type == "growth":
                discovery_context["target_object"] = ""
                discovery_context["target_room"] = ""
            atomic_ops = []
            for step in trajectory.steps:
                atomic_op = parse_scienceworld_action(step["action"], task_context=discovery_context)
                atomic_registry.setdefault(atomic_op.normalized_action, atomic_op)
                if (
                    atomic_op.action_type == "examine"
                    and atomic_op.args.get("object") == "{target_room}"
                    and task_context.get("target_room") == "kitchen"
                ):
                    raw_room_atomic = parse_scienceworld_action(f"examine {task_context['target_room']}", task_context={})
                    atomic_registry.setdefault(raw_room_atomic.normalized_action, raw_room_atomic)
                atomic_ops.append(atomic_op)
                for key, value in atomic_op.args.items():
                    if value.startswith("{") and key in atomic_op.placeholders:
                        continue
                    arg_candidate_counter[atomic_op.action_type][key][value] += 1
            normalized_signature = [atomic_op.normalized_action for atomic_op in atomic_ops if atomic_op.action_type not in {"unknown"}]
            action_type_signature = [atomic_op.action_type for atomic_op in atomic_ops if atomic_op.action_type not in {"unknown"}]
            if len(action_type_signature) < 2:
                continue
            success_sequences_by_group[(task_type, task_subtype)].append(
                {"action_types": action_type_signature, "normalized": normalized_signature}
            )
            signature_tuple = tuple(action_type_signature)
            full_sequence_counter[signature_tuple] += 1
            sequence_examples[signature_tuple].append(trajectory.task_description)
            representative_sequences[signature_tuple].append(normalized_signature)
            for phase_signature, normalized_chunk in _collect_phase_chunks("scienceworld", action_type_signature, normalized_signature):
                if not phase_signature:
                    continue
                phase_chunk_counter[phase_signature] += 1
                sequence_examples[phase_signature].append(trajectory.task_description)
                representative_phase_chunks[phase_signature].append(list(normalized_chunk))
            for start in range(0, len(action_type_signature)):
                for length in range(2, min(5, len(action_type_signature) - start) + 1):
                    type_subsequence = tuple(action_type_signature[start:start + length])
                    normalized_subsequence = tuple(normalized_signature[start:start + length])
                    segment_counter[type_subsequence] += 1
                    sequence_examples[type_subsequence].append(trajectory.task_description)
                    representative_subsequences[type_subsequence].append(list(normalized_subsequence))

        selected_signatures = _select_supported_signatures(
            full_sequence_counter=full_sequence_counter,
            chunk_counter=phase_chunk_counter,
            segment_counter=segment_counter,
            min_support=min_support,
            max_full_skills_per_task=max_full_skills_per_task,
            max_segment_skills_per_task=max_segment_skills_per_task,
            chunk_kind="phase",
        )

        for signature, support, skill_kind in selected_signatures:
            normalized_signature = _representative_signature_sequence(
                signature=signature,
                skill_kind=skill_kind,
                chunk_kind="phase",
                representative_sequences=representative_sequences,
                representative_chunk_sequences=representative_phase_chunks,
                representative_subsequences=representative_subsequences,
            )
            arg_candidates = _build_arg_candidates_from_signature(
                normalized_signature=normalized_signature,
                atomic_registry=atomic_registry,
                arg_candidate_counter=arg_candidate_counter,
            )
            skill = _heuristic_scienceworld_skill_metadata(
                task_type=task_type,
                action_signature=list(signature),
                support=support,
                examples=sequence_examples[signature],
                arg_candidates=arg_candidates,
            )
            skill_counter += 1
            skill = _attach_skill_execution_structure(
                skill=skill,
                skill_id=f"sgs_{task_type[:4]}_{skill_counter:03d}",
                skill_kind="segment" if skill_kind == "phase" else skill_kind,
                normalized_signature=normalized_signature,
                env_name="scienceworld",
                group_key=(task_type, task_subtype),
                atomic_registry=atomic_registry,
                failure_recovery_map=failure_recovery_map,
            )
            skill.task_subtype = task_subtype
            if failure_hints_by_task[(task_type, task_subtype)]:
                skill.failure_modes = _merge_failure_hints(skill.failure_modes, failure_hints_by_task[(task_type, task_subtype)])
            if use_llm_skill_abstraction:
                skill = _try_llm_refine_skill(skill, llm)
            skill_list.append(skill)

    atomic_counter = Counter()
    required_normalized_actions = set()
    for skill in skill_list:
        for normalized_action in skill.core_ops:
            required_normalized_actions.add(normalized_action)
            atomic_counter[normalized_action] += skill.support
        for normalized_action in skill.support_ops:
            required_normalized_actions.add(normalized_action)
            atomic_counter[normalized_action] += max(1, skill.support // 3)
        for normalized_action in skill.recovery_ops:
            required_normalized_actions.add(normalized_action)
            atomic_counter[normalized_action] += max(1, skill.support // 3)
    seed_required_normalized_actions = set(required_normalized_actions)
    for sequences in success_sequences_by_group.values():
        for sequence in sequences:
            normalized_sequence = sequence.get("normalized", []) or []
            for source_action, target_action in zip(normalized_sequence, normalized_sequence[1:]):
                if source_action in seed_required_normalized_actions or target_action in seed_required_normalized_actions:
                    required_normalized_actions.add(source_action)
                    required_normalized_actions.add(target_action)

    atomic_ops = []
    for normalized_action, atomic_op in atomic_registry.items():
        if normalized_action not in required_normalized_actions:
            continue
        atomic_op.op_id = f"atom_{len(atomic_ops):04d}"
        atomic_op.support = max(atomic_counter[normalized_action], 1)
        atomic_ops.append(atomic_op)

    normalized_to_op_id = {atomic_op.normalized_action: atomic_op.op_id for atomic_op in atomic_ops}
    for skill in skill_list:
        skill.core_ops = [normalized_to_op_id[action] for action in skill.core_ops if action in normalized_to_op_id]
        skill.support_ops = [normalized_to_op_id[action] for action in skill.support_ops if action in normalized_to_op_id]
        skill.recovery_ops = [normalized_to_op_id[action] for action in skill.recovery_ops if action in normalized_to_op_id]
    edge_specs = _infer_skill_transition_edges(skill_list, success_sequences_by_group)
    edge_specs.extend(_infer_node_support_recovery_edges(skill_list, atomic_ops))
    atomic_to_skills = defaultdict(list)
    for skill in skill_list:
        for op_id in skill.core_ops:
            if op_id not in atomic_to_skills[op_id]:
                atomic_to_skills[op_id].append(skill.skill_id)
    edge_specs.extend(_infer_atomic_transition_edges(success_sequences_by_group, normalized_to_op_id))
    edge_specs.extend(
        _infer_support_edges_from_success_sequences(
            "scienceworld",
            skill_list,
            success_sequences_by_group,
            normalized_to_op_id,
            atomic_registry,
        )
    )
    edge_specs.extend(_infer_failure_recovery_edges("scienceworld", failure_trajectories, normalized_to_op_id, atomic_to_skills))
    edge_specs.extend(
        _infer_failure_semantic_recovery_edges(
            "scienceworld",
            failure_trajectories,
            normalized_to_op_id,
            atomic_to_skills,
            atomic_registry,
            skill_list,
            llm=llm,
        )
    )
    referenced_atomic_ids = set()
    skill_ids = {skill.skill_id for skill in skill_list}
    for skill in skill_list:
        referenced_atomic_ids.update(skill.core_ops or [])
        referenced_atomic_ids.update(skill.support_ops or [])
        referenced_atomic_ids.update(skill.recovery_ops or [])
    for edge_spec in edge_specs:
        source = edge_spec.get("source")
        target = edge_spec.get("target")
        if source and source not in skill_ids:
            referenced_atomic_ids.add(source)
        if target and target not in skill_ids:
            referenced_atomic_ids.add(target)
    if referenced_atomic_ids:
        atomic_ops = [atomic_op for atomic_op in atomic_ops if atomic_op.op_id in referenced_atomic_ids]
        available_atomic_ids = {atomic_op.op_id for atomic_op in atomic_ops}
        for skill in skill_list:
            skill.core_ops = [op_id for op_id in skill.core_ops if op_id in available_atomic_ids]
            skill.support_ops = [op_id for op_id in skill.support_ops if op_id in available_atomic_ids]
            skill.recovery_ops = [op_id for op_id in skill.recovery_ops if op_id in available_atomic_ids]
        edge_specs = [
            edge_spec
            for edge_spec in edge_specs
            if (edge_spec.get("source") in skill_ids or edge_spec.get("source") in available_atomic_ids)
            and (edge_spec.get("target") in skill_ids or edge_spec.get("target") in available_atomic_ids)
        ]
    return atomic_ops, skill_list, edge_specs


WEBSHOP_ACTION_STAGE = {
    "search": "search",
    "click_product": "result",
    "select_size": "detail",
    "select_color": "detail",
    "inspect": "detail",
    "buy": "detail",
}
WEBSHOP_DETAIL_ACTIONS = {"select_size", "select_color", "inspect", "buy"}
WEBSHOP_STAGE_BASE_PRESTATES = {
    "search": ["has_search_bar"],
    "result": ["results_available"],
    "detail": ["detail_open"],
}
WEBSHOP_STAGE_BASE_POSTSTATES = {
    "search": ["stage=result"],
}
WEBSHOP_ACTION_PRESTATES = {
    "query": ("query_needed",),
    "variant": ("variant_sensitive", "variant_incomplete"),
    "evidence": ("evidence_sensitive", "evidence_needed"),
    "buy": ("buy_candidate",),
}
WEBSHOP_ACTION_POSTSTATES = {
    "click_product": ("stage=detail",),
    "variant": ("variant_progress",),
    "inspect": ("evidence_progress",),
    "buy": ("purchased",),
}
WEBSHOP_ACTION_TAGS = {
    "search": "query",
    "click_product": "candidate_selection",
    "buy": "buy_gate",
    "select_size": "size",
    "select_color": "color",
    "inspect": "hidden_specs",
}
WEBSHOP_GUIDANCE_TEXT = {
    "search": (
        "Query Focus",
        "Form a compact search query around the product type and hardest visible constraints. Drop overly rare variant names if recall collapses.",
        "Use this when deciding the next search query or when repeated searches return zero or irrelevant results.",
    ),
    "result": (
        "Result Selection",
        "Open the result whose title best matches the requested category and strongest visible constraints. Do not leave a short result page without checking its best candidate.",
        "Use this on a search-results page when choosing whether to open a product or refine the query.",
    ),
    "detail_buy": (
        "Verify Then Buy",
        "On the product page, set required variants first, verify price and hidden attributes, and buy only when enough evidence supports the requested constraints.",
        "Use this on a product detail page after opening a candidate item and before deciding to buy or go back.",
    ),
    "detail_inspect": (
        "Detail Verification",
        "On the product page, use available details and selectable options to test whether the item satisfies category, variant, and hidden-spec constraints.",
        "Use this on a product detail page when you still need to inspect features, description, or variants.",
    ),
    "mixed": (
        "Shopping Flow",
        "Move from query formulation to candidate selection to product verification while keeping category, variants, price, and hidden constraints aligned with the goal.",
        "Use this as overall guidance for completing the shopping task from search to purchase.",
    ),
}


def _infer_webshop_page_stage(action_signature: List[str], skill_kind: str = "") -> str:
    signature = list(action_signature)
    has_search = "search" in signature
    has_result = "click_product" in signature
    has_detail = any(action in signature for action in WEBSHOP_DETAIL_ACTIONS)
    if skill_kind == "full" or skill_kind == "canonical":
        if has_detail and has_search:
            return "mixed"
    if has_detail:
        return "detail"
    if has_result:
        return "result"
    if has_search:
        return "search"
    return "mixed"


def _webshop_stage_for_action_type(action_type: str) -> str:
    return WEBSHOP_ACTION_STAGE.get(action_type, "mixed")


def _collect_webshop_stage_chunks(action_types: List[str], normalized_signature: List[str]) -> List[Tuple[Tuple[str, ...], Tuple[str, ...]]]:
    chunks: List[Tuple[Tuple[str, ...], Tuple[str, ...]]] = []
    current_types: List[str] = []
    current_norm: List[str] = []
    current_stage = ""
    for action_type, normalized_action in zip(action_types, normalized_signature):
        stage = _webshop_stage_for_action_type(action_type)
        if stage == "mixed":
            if current_types:
                chunks.append((tuple(current_types), tuple(current_norm)))
                current_types = []
                current_norm = []
                current_stage = ""
            continue
        if current_stage and stage != current_stage and current_types:
            chunks.append((tuple(current_types), tuple(current_norm)))
            current_types = []
            current_norm = []
        current_stage = stage
        current_types.append(action_type)
        current_norm.append(normalized_action)
    if current_types:
        chunks.append((tuple(current_types), tuple(current_norm)))
    return chunks


def _extract_webshop_query_examples(normalized_signature: List[str], fallback_queries: List[str]) -> List[str]:
    outputs: List[str] = []
    for normalized_action in normalized_signature:
        if normalized_action.startswith("search|query="):
            query = normalized_action.split("search|query=", 1)[1].strip()
            if query and not (query.startswith("{") and query.endswith("}")) and query not in outputs:
                outputs.append(query)
    for query in fallback_queries:
        if query and query not in outputs:
            outputs.append(query)
    return outputs[:6]


def _webshop_step_phase(action_type: str, step_index: int = 0, total_steps: int = 0) -> str:
    return _webshop_stage_for_action_type(action_type)


def _webshop_constraint_signature(task_context: Optional[Dict[str, str]]) -> str:
    task_context = task_context or {}
    slots: List[str] = []
    for key, value in sorted(task_context.items()):
        if key in {"query", "product_phrase", "task_type"}:
            continue
        if key == "attribute_constraints" and isinstance(value, dict):
            for attr_key, attr_value in sorted(value.items()):
                if attr_value:
                    slots.append(f"attr:{canonicalize_action_string(attr_key)}")
            continue
        if isinstance(value, (list, tuple, set)):
            if any(value):
                slots.append(key)
            continue
        if value:
            slots.append(key)
    return "+".join(slots) if slots else "none"


def _webshop_skeleton_args(
    action_type: str,
    task_context: Optional[Dict[str, str]] = None,
    phase: str = "",
) -> Tuple[Dict[str, str], Dict[str, str]]:
    if action_type == "search":
        args, placeholders = {"query": "{query}"}, {"query": "query"}
    elif action_type == "click_product":
        args, placeholders = {"asin": "{product_asin}"}, {"asin": "product_asin"}
    elif action_type == "select_size":
        args, placeholders = {"value": "{size_constraint}"}, {"value": "size_constraint"}
    elif action_type == "select_color":
        args, placeholders = {"value": "{color_constraint}"}, {"value": "color_constraint"}
    elif action_type == "inspect":
        args, placeholders = {"target": "{evidence_section}"}, {"target": "evidence_section"}
    elif action_type == "navigate":
        args, placeholders = {"target": "{navigation_target}"}, {"target": "navigation_target"}
    elif action_type == "click":
        args, placeholders = {"target": "{target}"}, {"target": "target"}
    elif action_type == "unknown":
        args, placeholders = {"raw": "{raw_action}"}, {"raw": "raw_action"}
    else:
        args, placeholders = {}, {}

    if task_context:
        task_type = task_context.get("task_type") or infer_webshop_task_type(" ".join(str(v) for v in task_context.values()))
        if task_type:
            args["task_type"] = task_type
        args["constraint_slots"] = _webshop_constraint_signature(task_context)
    if phase:
        args["phase"] = phase
    return args, placeholders


def _webshop_skeleton_atomic_op(
    atomic_op: AtomicOp,
    task_context: Optional[Dict[str, str]] = None,
    phase: str = "",
) -> AtomicOp:
    args, placeholders = _webshop_skeleton_args(atomic_op.action_type, task_context=task_context, phase=phase)
    normalized = "|".join([atomic_op.action_type] + [f"{key}={args[key]}" for key in sorted(args.keys())])
    return AtomicOp(
        op_id=normalized,
        env_name="webshop",
        action_type=atomic_op.action_type,
        args=args,
        raw_action=normalized,
        normalized_action=normalized,
        placeholders=placeholders,
        support=atomic_op.support,
    )


def _webshop_skeleton_action_key(
    action_or_atomic,
    trajectory: Optional[TrajectoryRecord] = None,
    step_index: int = 0,
    total_steps: int = 0,
) -> str:
    if isinstance(action_or_atomic, AtomicOp):
        task_context = parse_webshop_goal(trajectory.task_description) if trajectory else {}
        if task_context and not task_context.get("task_type"):
            task_context["task_type"] = infer_webshop_task_type(trajectory.task_description)
        phase = _webshop_step_phase(action_or_atomic.action_type, step_index, total_steps)
        return _webshop_skeleton_atomic_op(action_or_atomic, task_context=task_context, phase=phase).normalized_action
    action_type = str(action_or_atomic or "").split("|", 1)[0].strip()
    if not action_type:
        return ""
    args, _ = _webshop_skeleton_args(action_type)
    return "|".join([action_type] + [f"{key}={args[key]}" for key in sorted(args.keys())])


def _webshop_register_atomic_instance(
    atomic_op: AtomicOp,
    atomic_registry: Dict[str, AtomicOp],
    arg_candidate_counter: Dict,
    task_context: Optional[Dict[str, str]] = None,
    phase: str = "",
) -> str:
    task_context = task_context or {}
    skeleton = _webshop_skeleton_atomic_op(atomic_op, task_context=task_context, phase=phase)
    atomic_registry.setdefault(skeleton.normalized_action, skeleton)
    for key, value in (atomic_op.args or {}).items():
        if not value or (isinstance(value, str) and value.startswith("{") and key in atomic_op.placeholders):
            continue
        arg_candidate_counter[atomic_op.action_type][key][value] += 1
    raw_action = str(atomic_op.raw_action or "")
    lowered_raw = raw_action.strip().lower()
    if lowered_raw.startswith("click[") and lowered_raw.endswith("]"):
        clicked_value = canonicalize_action_string(raw_action[6:-1])
        if atomic_op.action_type == "click_product" and clicked_value:
            arg_candidate_counter[atomic_op.action_type]["asin"][clicked_value] += 1
        elif atomic_op.action_type in {"select_size", "select_color"} and clicked_value:
            arg_candidate_counter[atomic_op.action_type]["value"][clicked_value] += 1
            slot_key = "size" if atomic_op.action_type == "select_size" else "color"
            arg_candidate_counter[atomic_op.action_type][slot_key][clicked_value] += 1
        elif atomic_op.action_type in {"inspect", "navigate", "click"} and clicked_value:
            arg_candidate_counter[atomic_op.action_type]["target"][clicked_value] += 1
    if atomic_op.action_type == "select_size" and task_context.get("size"):
        arg_candidate_counter[atomic_op.action_type]["size"][canonicalize_action_string(task_context["size"])] += 1
        arg_candidate_counter[atomic_op.action_type]["value"][canonicalize_action_string(task_context["size"])] += 1
    if atomic_op.action_type == "select_color" and task_context.get("color"):
        arg_candidate_counter[atomic_op.action_type]["color"][canonicalize_action_string(task_context["color"])] += 1
        arg_candidate_counter[atomic_op.action_type]["value"][canonicalize_action_string(task_context["color"])] += 1
    return skeleton.normalized_action


def _webshop_sequence_action_examples(sequence_pool: List[List[str]], limit: int = 8) -> List[str]:
    outputs: List[str] = []
    for sequence in sorted(sequence_pool or [], key=_sequence_quality, reverse=True):
        for action in sequence:
            if action and action not in outputs:
                outputs.append(action)
                if len(outputs) >= limit:
                    return outputs
    return outputs


def _webshop_arg_candidates_for_signature(
    normalized_signature: List[str],
    atomic_registry: Dict[str, AtomicOp],
    arg_candidate_counter: Dict,
    limit: int = 10,
) -> Dict[str, List[str]]:
    arg_candidates: Dict[str, List[str]] = {}
    for normalized_action in normalized_signature:
        atomic_op = atomic_registry.get(normalized_action)
        if not atomic_op:
            continue
        candidate_keys = set((atomic_op.args or {}).keys()) | set(arg_candidate_counter[atomic_op.action_type].keys())
        for arg_key in sorted(candidate_keys):
            ranked_values = [value for value, _ in arg_candidate_counter[atomic_op.action_type][arg_key].most_common(limit)]
            if ranked_values:
                arg_candidates.setdefault(arg_key, [])
            for value in ranked_values:
                if value not in arg_candidates[arg_key]:
                    arg_candidates[arg_key].append(value)
    return arg_candidates


def _webshop_prestates(page_stage: str, action_signature: List[str], constraint_tags: List[str]) -> List[str]:
    states = [f"stage={page_stage}"]
    states.extend(WEBSHOP_STAGE_BASE_PRESTATES.get(page_stage, []))
    if "query" in constraint_tags:
        states.extend(WEBSHOP_ACTION_PRESTATES["query"])
    if "size" in constraint_tags or "color" in constraint_tags:
        states.append(WEBSHOP_ACTION_PRESTATES["variant"][0])
    if "hidden_specs" in constraint_tags or "feature" in constraint_tags:
        states.append(WEBSHOP_ACTION_PRESTATES["evidence"][0])
    if any(action in action_signature for action in ["select_size", "select_color"]):
        states.append(WEBSHOP_ACTION_PRESTATES["variant"][1])
    if "inspect" in action_signature:
        states.append(WEBSHOP_ACTION_PRESTATES["evidence"][1])
    if "buy" in action_signature:
        states.extend(WEBSHOP_ACTION_PRESTATES["buy"])
    return states


def _webshop_poststates(page_stage: str, action_signature: List[str]) -> List[str]:
    effects = list(WEBSHOP_STAGE_BASE_POSTSTATES.get(page_stage, []))
    if page_stage == "result" and "click_product" in action_signature:
        effects.extend(WEBSHOP_ACTION_POSTSTATES["click_product"])
    if any(action in action_signature for action in ["select_size", "select_color"]):
        effects.extend(WEBSHOP_ACTION_POSTSTATES["variant"])
    if "inspect" in action_signature:
        effects.extend(WEBSHOP_ACTION_POSTSTATES["inspect"])
    if "buy" in action_signature:
        effects.extend(WEBSHOP_ACTION_POSTSTATES["buy"])
    return effects


def _webshop_constraint_tags(task_type: str, examples: List[str], action_signature: List[str]) -> List[str]:
    tags = {"category"}
    for action in action_signature:
        tag = WEBSHOP_ACTION_TAGS.get(action)
        if tag:
            tags.add(tag)

    for example in examples[:6]:
        parsed = parse_webshop_goal(example)
        if parsed.get("price_upper"):
            tags.add("price")
        if parsed.get("size"):
            tags.add("size")
        if parsed.get("color"):
            tags.add("color")
        if parsed.get("required_terms"):
            tags.add("feature")
        for key in parsed.get("attribute_constraints", {}).keys():
            if key not in {"size", "color"}:
                tags.add(key)
        if parsed.get("gender"):
            tags.add("gender")
        if parsed.get("product_phrase"):
            tags.add(parsed["product_phrase"])
    if task_type:
        tags.add(task_type)
    return sorted(tags)


def _webshop_skill_guidance_text(task_type: str, page_stage: str, action_signature: List[str], constraint_tags: List[str]) -> tuple[str, str, str]:
    task_label = task_type.replace("_", " ") if task_type else "product"
    guidance_key = page_stage
    if page_stage == "detail":
        guidance_key = "detail_buy" if "buy" in set(action_signature) else "detail_inspect"
    title_suffix, principle, when_to_apply = WEBSHOP_GUIDANCE_TEXT.get(guidance_key, WEBSHOP_GUIDANCE_TEXT["mixed"])
    title = f"{task_label.title()} {title_suffix}"

    if "price" in constraint_tags and "price" not in principle.lower():
        principle += " Always verify that the chosen variant stays within budget."
    if "hidden_specs" in constraint_tags or "feature" in constraint_tags:
        principle += " Check features or description for constraints that are not obvious from the title."
    return title, principle, when_to_apply


def _heuristic_webshop_skill_metadata(
    task_type: str,
    action_signature: List[str],
    support: int,
    examples: List[str],
    arg_candidates: Dict[str, List[str]],
    query_examples: List[str],
) -> Skill:
    page_stage = _infer_webshop_page_stage(action_signature)
    constraint_tags = _webshop_constraint_tags(task_type, examples, action_signature)
    prestates = _webshop_prestates(page_stage, action_signature, constraint_tags)
    poststates = _webshop_poststates(page_stage, action_signature)
    title, principle, when_to_apply = _webshop_skill_guidance_text(task_type, page_stage, action_signature, constraint_tags)
    description = (
        "Search for a candidate product, open the product page, configure required options if present, "
        "and complete the purchase when the candidate satisfies the constraints."
    )
    failure_modes = [
        "The search query is too narrow or too broad, leading to irrelevant products.",
        "The agent selects or configures options on a product that does not satisfy the goal.",
    ]
    return Skill(
        skill_id="",
        env_name="webshop",
        task_type=task_type,
        name=f"{task_type.replace('_', ' ').title()} Shopping Skill {support}",
        title=title,
        principle=principle,
        when_to_apply=when_to_apply,
        page_stage=page_stage,
        constraint_tags=constraint_tags,
        prestates=prestates,
        poststates=poststates,
        query_examples=query_examples[:6],
        action_examples=[],
        description=description,
        core_ops=[],
        failure_modes=failure_modes,
        examples=examples[:3],
        support=support,
        action_signature=action_signature,
        arg_candidates=arg_candidates,
    )


def discover_webshop_skills(
    successful_trajectories: List[TrajectoryRecord],
    failure_trajectories: List[TrajectoryRecord] = None,
    llm: OpenAILLM = None,
    use_llm_skill_abstraction: bool = True,
    min_support: int = 2,
    max_full_skills_per_task: int = 2,
    max_segment_skills_per_task: int = 4,
):
    failure_trajectories = failure_trajectories or []
    atomic_registry = {}
    skill_list = []
    failure_recovery_map = _failure_recovery_counters(
        "webshop",
        failure_trajectories,
        normalize_action_key=_webshop_skeleton_action_key,
    )
    grouped_trajectories = defaultdict(list)
    success_sequences_by_group = defaultdict(list)
    for trajectory in successful_trajectories:
        grouped_trajectories[trajectory.task_type].append(trajectory)
    failure_hints_by_task = _collect_failure_hints_by_key(
        failure_trajectories,
        key_fn=lambda trajectory: trajectory.task_type,
    )

    skill_counter = 0
    for task_type, trajectories in grouped_trajectories.items():
        full_sequence_counter = Counter()
        segment_counter = Counter()
        stage_chunk_counter = Counter()
        sequence_examples = defaultdict(list)
        representative_sequences = defaultdict(list)
        representative_subsequences = defaultdict(list)
        representative_stage_chunks = defaultdict(list)
        concrete_representative_sequences = defaultdict(list)
        concrete_representative_subsequences = defaultdict(list)
        concrete_representative_stage_chunks = defaultdict(list)
        arg_candidate_counter = defaultdict(lambda: defaultdict(Counter))

        for trajectory in trajectories:
            task_context = parse_webshop_goal(trajectory.task_description)
            parsed_steps = []
            total_steps = len(trajectory.steps)
            for step_index, step in enumerate(trajectory.steps):
                atomic_op = parse_webshop_action(step["action"], task_context=task_context)
                skeleton_action = _webshop_register_atomic_instance(
                    atomic_op=atomic_op,
                    atomic_registry=atomic_registry,
                    arg_candidate_counter=arg_candidate_counter,
                    task_context=task_context,
                    phase=_webshop_step_phase(atomic_op.action_type, step_index, total_steps),
                )
                parsed_steps.append((atomic_op, skeleton_action))
            normalized_signature = [skeleton_action for atomic_op, skeleton_action in parsed_steps if atomic_op.action_type not in {"navigate"}]
            concrete_signature = [atomic_op.normalized_action for atomic_op, _ in parsed_steps if atomic_op.action_type not in {"navigate"}]
            action_type_signature = [atomic_op.action_type for atomic_op, _ in parsed_steps if atomic_op.action_type not in {"navigate"}]
            if len(action_type_signature) < 2:
                continue
            success_sequences_by_group[(task_type, task_type)].append(
                {"action_types": action_type_signature, "normalized": normalized_signature}
            )
            signature_tuple = tuple(action_type_signature)
            full_sequence_counter[signature_tuple] += 1
            sequence_examples[signature_tuple].append(trajectory.task_description)
            representative_sequences[signature_tuple].append(normalized_signature)
            concrete_representative_sequences[signature_tuple].append(concrete_signature)
            for stage_signature, normalized_chunk in _collect_webshop_stage_chunks(action_type_signature, normalized_signature):
                if not stage_signature:
                    continue
                stage_chunk_counter[stage_signature] += 1
                sequence_examples[stage_signature].append(trajectory.task_description)
                representative_stage_chunks[stage_signature].append(list(normalized_chunk))
                for concrete_stage_signature, concrete_chunk in _collect_webshop_stage_chunks(action_type_signature, concrete_signature):
                    if concrete_stage_signature == stage_signature:
                        concrete_representative_stage_chunks[stage_signature].append(list(concrete_chunk))
                        break
            for start in range(0, len(action_type_signature)):
                for length in range(2, min(5, len(action_type_signature) - start) + 1):
                    type_subsequence = tuple(action_type_signature[start:start + length])
                    normalized_subsequence = tuple(normalized_signature[start:start + length])
                    concrete_subsequence = tuple(concrete_signature[start:start + length])
                    segment_counter[type_subsequence] += 1
                    sequence_examples[type_subsequence].append(trajectory.task_description)
                    representative_subsequences[type_subsequence].append(list(normalized_subsequence))
                    concrete_representative_subsequences[type_subsequence].append(list(concrete_subsequence))

        selected_signatures = _select_supported_signatures(
            full_sequence_counter=full_sequence_counter,
            chunk_counter=stage_chunk_counter,
            segment_counter=segment_counter,
            min_support=min_support,
            max_full_skills_per_task=max_full_skills_per_task,
            max_segment_skills_per_task=max_segment_skills_per_task,
            chunk_kind="stage",
        )

        for signature, support, skill_kind in selected_signatures:
            normalized_signature = _representative_signature_sequence(
                signature=signature,
                skill_kind=skill_kind,
                chunk_kind="stage",
                representative_sequences=representative_sequences,
                representative_chunk_sequences=representative_stage_chunks,
                representative_subsequences=representative_subsequences,
            )
            concrete_signature = _representative_signature_sequence(
                signature=signature,
                skill_kind=skill_kind,
                chunk_kind="stage",
                representative_sequences=concrete_representative_sequences,
                representative_chunk_sequences=concrete_representative_stage_chunks,
                representative_subsequences=concrete_representative_subsequences,
            )
            concrete_examples = _webshop_sequence_action_examples([concrete_signature])
            arg_candidates = _webshop_arg_candidates_for_signature(
                normalized_signature=normalized_signature,
                atomic_registry=atomic_registry,
                arg_candidate_counter=arg_candidate_counter,
            )
            query_examples = _extract_webshop_query_examples(concrete_examples, arg_candidates.get("query", []))
            skill = _heuristic_webshop_skill_metadata(
                task_type=task_type,
                action_signature=list(signature),
                support=support,
                examples=sequence_examples[signature],
                arg_candidates=arg_candidates,
                query_examples=query_examples,
            )
            skill_counter += 1
            skill = _attach_skill_execution_structure(
                skill=skill,
                skill_id=f"sgw_{task_type[:4]}_{skill_counter:03d}",
                skill_kind="segment" if skill_kind == "stage" else skill_kind,
                normalized_signature=normalized_signature,
                env_name="webshop",
                group_key=(task_type, task_type),
                atomic_registry=atomic_registry,
                failure_recovery_map=failure_recovery_map,
            )
            skill.action_examples = concrete_examples[:8]
            if failure_hints_by_task[task_type]:
                skill.failure_modes = _merge_failure_hints(skill.failure_modes, failure_hints_by_task[task_type])
            if use_llm_skill_abstraction:
                skill = _try_llm_refine_skill(skill, llm)
            skill_list.append(skill)

    atomic_ops = []
    atomic_counter = Counter()
    for skill in skill_list:
        for normalized_action in skill.core_ops:
            atomic_counter[normalized_action] += skill.support
        for normalized_action in skill.support_ops:
            atomic_counter[normalized_action] += max(1, skill.support // 3)
        for normalized_action in skill.recovery_ops:
            atomic_counter[normalized_action] += max(1, skill.support // 3)
    for normalized_action, atomic_op in atomic_registry.items():
        atomic_op.op_id = f"atom_{len(atomic_ops):04d}"
        atomic_op.support = atomic_counter[normalized_action]
        atomic_ops.append(atomic_op)

    normalized_to_op_id = {atomic_op.normalized_action: atomic_op.op_id for atomic_op in atomic_ops}
    for skill in skill_list:
        skill.core_ops = [normalized_to_op_id[action] for action in skill.core_ops if action in normalized_to_op_id]
        skill.support_ops = [normalized_to_op_id[action] for action in skill.support_ops if action in normalized_to_op_id]
        skill.recovery_ops = [normalized_to_op_id[action] for action in skill.recovery_ops if action in normalized_to_op_id]

    edge_specs = _infer_skill_transition_edges(skill_list, success_sequences_by_group)
    edge_specs.extend(_infer_node_support_recovery_edges(skill_list, atomic_ops))
    atomic_to_skills = defaultdict(list)
    for skill in skill_list:
        for op_id in skill.core_ops:
            if op_id not in atomic_to_skills[op_id]:
                atomic_to_skills[op_id].append(skill.skill_id)
    edge_specs.extend(_infer_atomic_transition_edges(success_sequences_by_group, normalized_to_op_id))
    edge_specs.extend(
        _infer_support_edges_from_success_sequences(
            "webshop",
            skill_list,
            success_sequences_by_group,
            normalized_to_op_id,
            atomic_registry,
        )
    )
    edge_specs.extend(
        _infer_failure_recovery_edges(
            "webshop",
            failure_trajectories,
            normalized_to_op_id,
            atomic_to_skills,
            normalize_action_key=_webshop_skeleton_action_key,
        )
    )
    edge_specs.extend(
        _infer_failure_semantic_recovery_edges(
            "webshop",
            failure_trajectories,
            normalized_to_op_id,
            atomic_to_skills,
            atomic_registry,
            skill_list,
            llm=llm,
            normalize_action_key=_webshop_skeleton_action_key,
        )
    )
    return atomic_ops, skill_list, edge_specs
