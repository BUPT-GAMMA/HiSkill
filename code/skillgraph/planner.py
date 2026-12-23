from collections import Counter
from typing import Dict, List

import networkx as nx

from .skill_graph import edge_has_type


def _skill_action_types(graph: nx.DiGraph, skill_node: Dict) -> List[str]:
    action_types = []
    for op_id in skill_node.get("core_ops", []):
        if op_id in graph.nodes:
            action_types.append(graph.nodes[op_id].get("action_type", "unknown"))
    return action_types


def _neighbor_skill_ids(graph: nx.DiGraph, skill_id: str, edge_types: set[str]) -> set[str]:
    outputs = set()
    if skill_id not in graph:
        return outputs
    for _, dst, edge_data in graph.out_edges(skill_id, data=True):
        if graph.nodes[dst].get("node_type") == "skill" and any(edge_has_type(edge_data, edge_type) for edge_type in edge_types):
            outputs.add(dst)
    return outputs


def _target_pattern_from_candidates(graph: nx.DiGraph, candidate_skills: List[Dict]) -> List[str]:
    if not candidate_skills:
        return []
    ranked = []
    for candidate_skill in candidate_skills[:4]:
        if candidate_skill["node_id"] not in graph.nodes:
            continue
        skill_node = graph.nodes[candidate_skill["node_id"]]
        action_types = _skill_action_types(graph, skill_node)
        if not action_types:
            continue
        ranked.append(
            (
                candidate_skill.get("skill_kind") != "full",
                candidate_skill.get("selection_priority", candidate_skill.get("retrieval_rank", 10**6)),
                -candidate_skill.get("support", 0),
                -len(action_types),
                action_types,
            )
        )
    if ranked:
        ranked.sort()
        return ranked[0][-1]
    counter = Counter()
    for candidate_skill in candidate_skills[:4]:
        if candidate_skill["node_id"] not in graph.nodes:
            continue
        action_types = tuple(_skill_action_types(graph, graph.nodes[candidate_skill["node_id"]]))
        if action_types:
            counter[action_types] += int(candidate_skill.get("support", 1) or 1)
    if not counter:
        return []
    return list(counter.most_common(1)[0][0])


def _skill_kind_bonus(skill: Dict) -> float:
    kind = skill.get("skill_kind", "")
    if kind == "full":
        return 2.2
    if kind == "canonical":
        return 1.8
    return 0.0


def _skill_coverage_score(graph: nx.DiGraph, skill: Dict) -> float:
    action_types = _skill_action_types(graph, skill)
    if not action_types:
        return 0.0
    unique_types = set(action_types)
    return (
        _skill_kind_bonus(skill)
        + 0.55 * len(unique_types)
        + 0.10 * min(8, len(action_types))
        + 0.03 * min(20, int(skill.get("support", 0) or 0))
    )


def _task_specific_skill_bonus(skill: Dict, task_context: Dict[str, str]) -> float:
    arg_candidates = skill.get("arg_candidates", {}) or {}
    source_by_object = arg_candidates.get("source_by_object", {}) or {}
    source_candidates = arg_candidates.get("source", []) or []
    target_object = task_context.get("target_object", "")
    target_receptacle = task_context.get("target_receptacle", "")
    toggle_object = task_context.get("toggle_object", "")
    bonus = 0.0
    if target_object and target_object in source_by_object:
        bonus += 2.2
        object_sources = " ".join(source_by_object.get(target_object, [])).lower()
        if target_receptacle and target_receptacle in object_sources:
            bonus += 0.45
    if target_receptacle and any(target_receptacle in str(source).lower() for source in source_candidates):
        bonus += 0.35
    examples_text = " ".join(skill.get("examples", [])[:4]).lower()
    if target_object and target_object in examples_text:
        bonus += 0.45
    if target_receptacle and target_receptacle in examples_text:
        bonus += 0.55
    if toggle_object and toggle_object in examples_text:
        bonus += 0.25
    return bonus


def _plan_skill_priority(graph: nx.DiGraph, skill: Dict, task_context: Dict[str, str]) -> tuple:
    retrieval_score = float(skill.get("retrieval_score", 0.0) or 0.0)
    selection_priority = int(skill.get("selection_priority", skill.get("retrieval_rank", 10**6)) or 10**6)
    return (
        -_task_specific_skill_bonus(skill, task_context),
        -_skill_coverage_score(graph, skill),
        selection_priority,
        int(skill.get("retrieval_rank", 10**6) or 10**6),
        -retrieval_score,
        -int(skill.get("support", 0) or 0),
    )


def _edge_atomic_ids(graph: nx.DiGraph, skill_id: str, edge_types: set[str]) -> List[str]:
    outputs = []
    if skill_id not in graph:
        return outputs
    for _, dst, edge_data in graph.out_edges(skill_id, data=True):
        if graph.nodes[dst].get("node_type") == "atomic" and any(edge_has_type(edge_data, edge_type) for edge_type in edge_types):
            outputs.append(dst)
    for src, _, edge_data in graph.in_edges(skill_id, data=True):
        if graph.nodes[src].get("node_type") == "atomic" and any(edge_has_type(edge_data, edge_type) for edge_type in edge_types):
            outputs.append(src)
    return outputs


def _state_transition_bonus(source_skill: Dict, target_skill: Dict) -> float:
    source_poststates = set(source_skill.get("poststates", []) or [])
    target_prestates = set(target_skill.get("prestates", []) or [])
    if not source_poststates or not target_prestates:
        return 0.0
    overlap = source_poststates & target_prestates
    if not overlap:
        return -0.15
    return 0.35 * (len(overlap) / max(1, len(target_prestates)))


def compose_plan_from_retrieval(graph: nx.DiGraph, retrieved: Dict, use_graph_edges: bool = True) -> Dict:
    task_type = retrieved["task_type"]
    task_context = retrieved.get("task_context", {})
    selected_plan = []
    covered = []

    candidate_skills = sorted(
        retrieved["skills"],
        key=lambda skill: _plan_skill_priority(graph, skill, task_context),
    )

    if not use_graph_edges:
        if candidate_skills:
            for candidate_skill in candidate_skills[:2]:
                selected_plan.append({"type": "skill", "id": candidate_skill["node_id"], "reason": "node_only_rank"})
        else:
            for atomic_op in retrieved["atomic_ops"][:4]:
                selected_plan.append({"type": "atomic", "id": atomic_op["node_id"], "reason": "node_only_atomic"})
        return {
            "task_type": task_type,
            "task_context": retrieved["task_context"],
            "plan": selected_plan,
        }

    if candidate_skills:
        best_skill = candidate_skills[0]
        selected_plan.append({"type": "skill", "id": best_skill["node_id"], "reason": "highest_support"})
        covered.extend(_skill_action_types(graph, best_skill))

    if candidate_skills:
        if use_graph_edges and selected_plan and selected_plan[0]["type"] == "skill":
            first_skill_id = selected_plan[0]["id"]
            preferred_neighbors = _neighbor_skill_ids(graph, first_skill_id, {"can_follow"})
            if preferred_neighbors:
                edge_priority = sorted(
                    [skill for skill in candidate_skills[1:] if skill["node_id"] in preferred_neighbors],
                    key=lambda skill: (
                        -_skill_coverage_score(graph, skill),
                        skill.get("selection_priority", 10**6),
                        -skill.get("retrieval_score", 0.0),
                        -skill.get("support", 0),
                    ),
                )
                remaining_candidates = [skill for skill in candidate_skills[1:] if skill["node_id"] not in preferred_neighbors]
                candidate_skills = [candidate_skills[0]] + edge_priority + remaining_candidates
        for candidate_skill in candidate_skills[1:]:
            if candidate_skill["node_id"] == selected_plan[0]["id"]:
                continue
            skill_types = _skill_action_types(graph, candidate_skill)
            contribution = [action_type for action_type in skill_types if action_type not in covered]
            transition_bonus = 0.0
            if selected_plan and selected_plan[0]["type"] == "skill":
                transition_bonus = _state_transition_bonus(
                    graph.nodes[selected_plan[0]["id"]],
                    graph.nodes[candidate_skill["node_id"]],
                )
            if contribution or candidate_skill.get("skill_kind") == "segment" or transition_bonus > 0.0:
                reason = "augment_plan"
                if use_graph_edges and selected_plan and selected_plan[0]["type"] == "skill":
                    first_skill_id = selected_plan[0]["id"]
                    if candidate_skill["node_id"] in _neighbor_skill_ids(graph, first_skill_id, {"can_follow"}):
                        reason = "edge_can_follow"
                    elif transition_bonus > 0.0:
                        reason = "state_transition"
                selected_plan.append({"type": "skill", "id": candidate_skill["node_id"], "reason": reason})
                covered.extend(contribution)
            if len(selected_plan) >= 2:
                break

    target_pattern = _target_pattern_from_candidates(graph, candidate_skills)
    if target_pattern and covered != target_pattern:
        uncovered = []
        remaining = list(target_pattern)
        for action_type in covered:
            if action_type in remaining:
                remaining.remove(action_type)
        for candidate_skill in candidate_skills[1:]:
            skill_types = _skill_action_types(graph, candidate_skill)
            contribution = [action_type for action_type in skill_types if action_type in remaining]
            if contribution:
                reason = "cover_remaining_pattern"
                selected_plan.append({"type": "skill", "id": candidate_skill["node_id"], "reason": reason})
                for action_type in contribution:
                    if action_type in remaining:
                        remaining.remove(action_type)
        if remaining:
            if use_graph_edges:
                support_atomic_ids = []
                recovery_atomic_ids = []
                for item in selected_plan:
                    if item.get("type") != "skill":
                        continue
                    support_atomic_ids.extend(_edge_atomic_ids(graph, item["id"], {"supports"}))
                    recovery_atomic_ids.extend(_edge_atomic_ids(graph, item["id"], {"recovers_with"}))
                prioritized_atomic_ids = []
                for atomic_id in support_atomic_ids + recovery_atomic_ids:
                    if atomic_id not in prioritized_atomic_ids:
                        prioritized_atomic_ids.append(atomic_id)
                prioritized_atomics = [
                    atomic_op for atomic_op in retrieved["atomic_ops"]
                    if atomic_op["node_id"] in prioritized_atomic_ids
                ]
                for atomic_op in prioritized_atomics:
                    if atomic_op.get("action_type") in remaining and all(
                        not (item.get("type") == "atomic" and item.get("id") == atomic_op["node_id"])
                        for item in selected_plan
                    ):
                        selected_plan.append({"type": "atomic", "id": atomic_op["node_id"], "reason": "edge_support_or_recover"})
                        if atomic_op.get("action_type") in remaining:
                            remaining.remove(atomic_op.get("action_type"))
            for action_type in remaining:
                for atomic_op in retrieved["atomic_ops"]:
                    if atomic_op.get("action_type") == action_type:
                        uncovered.append({"type": "atomic", "id": atomic_op["node_id"], "reason": "fill_pattern_gap"})
                        break
            selected_plan.extend(uncovered)

    if not selected_plan:
        for atomic_op in retrieved["atomic_ops"][:4]:
            selected_plan.append({"type": "atomic", "id": atomic_op["node_id"], "reason": "fallback_atomic"})

    return {
        "task_type": task_type,
        "task_context": retrieved["task_context"],
        "plan": selected_plan,
    }
