from typing import Dict, List, Optional

import networkx as nx
from networkx.readwrite import json_graph

from .atomic_schema import AtomicOp
from .skill_schema import Skill


def edge_has_type(edge_data: Dict, edge_type: str) -> bool:
    if not edge_type:
        return False
    if edge_data.get("edge_type") == edge_type:
        return True
    return edge_type in (edge_data.get("edge_types") or [])


def edge_attr(edge_data: Dict, edge_type: str, attr_name: str, default=None):
    typed = (edge_data.get("edge_attrs_by_type") or {}).get(edge_type, {})
    if attr_name in typed:
        return typed[attr_name]
    return edge_data.get(attr_name, default)


def add_typed_edge(graph: nx.DiGraph, source: str, target: str, edge_type: str, **attrs) -> None:
    if not source or not target or not edge_type:
        return
    if graph.has_edge(source, target):
        edge_data = graph.get_edge_data(source, target)
        edge_types = list(edge_data.get("edge_types") or ([edge_data["edge_type"]] if edge_data.get("edge_type") else []))
        if edge_type not in edge_types:
            edge_types.append(edge_type)
        edge_data["edge_types"] = edge_types
        edge_data["edge_type"] = edge_types[0]
        edge_attrs_by_type = edge_data.setdefault("edge_attrs_by_type", {})
        existing = dict(edge_attrs_by_type.get(edge_type, {}))
        for key, value in attrs.items():
            if key == "count":
                existing[key] = int(existing.get(key, 0) or 0) + int(value or 0)
            elif key == "confidence":
                existing[key] = max(float(existing.get(key, 0.0) or 0.0), float(value or 0.0))
            elif key == "order":
                if key not in existing:
                    existing[key] = int(value)
                else:
                    existing[key] = min(int(existing[key]), int(value))
            else:
                existing[key] = value
        edge_attrs_by_type[edge_type] = existing
        return
    graph.add_edge(
        source,
        target,
        edge_type=edge_type,
        edge_types=[edge_type],
        edge_attrs_by_type={edge_type: dict(attrs)},
        **attrs,
    )


def _atomic_state_predicates(env_name: str, action_type: str) -> tuple[List[str], List[str]]:
    prestates: List[str] = []
    poststates: List[str] = []
    if env_name == "webshop":
        if action_type == "search":
            prestates.append("stage=search")
            poststates.append("stage=result")
        elif action_type == "click_product":
            prestates.append("stage=result")
            poststates.append("stage=detail")
        elif action_type in {"select_size", "select_color"}:
            prestates.append("variant_sensitive")
            poststates.append("variant_progress")
        elif action_type == "inspect":
            prestates.append("evidence_needed")
            poststates.append("evidence_progress")
        elif action_type == "buy":
            prestates.append("buy_candidate")
            poststates.append("goal_completed")
    else:
        if action_type in {"go_to", "teleport"}:
            prestates.append("navigation_needed")
            poststates.append("location_progress")
        if action_type in {"take", "pick_up"}:
            prestates.append("target_located")
            poststates.append("holding_target")
        if action_type in {"focus", "look_at", "examine", "read"}:
            prestates.append("target_visible")
            poststates.append("target_observed")
        if action_type == "look_around":
            prestates.append("room_unscanned")
            poststates.extend(["target_visible", "target_located"])
        if action_type == "move":
            prestates.append("holding_target")
            poststates.append("target_placed")
        if action_type in {"heat", "cool", "clean", "activate", "use", "connect", "disconnect", "pour", "mix"}:
            prestates.append("tool_ready")
            poststates.append("process_progress")
        if action_type in {"wait", "wait1"}:
            prestates.append("process_started")
            poststates.append("time_progress")
    return sorted(set(prestates)), sorted(set(poststates))


def build_unified_skill_graph(
    atomic_ops: List[AtomicOp],
    skills: List[Skill],
    skill_edge_specs: Optional[List[Dict]] = None,
) -> nx.DiGraph:
    graph = nx.DiGraph()

    op_id_to_atomic = {atomic_op.op_id: atomic_op for atomic_op in atomic_ops}
    for atomic_op in atomic_ops:
        graph.add_node(
            atomic_op.op_id,
            node_type="atomic",
            env_name=atomic_op.env_name,
            action_type=atomic_op.action_type,
            raw_action=atomic_op.raw_action,
            normalized_action=atomic_op.normalized_action,
            support=atomic_op.support,
            args=atomic_op.args,
            placeholders=atomic_op.placeholders,
            prestates=_atomic_state_predicates(atomic_op.env_name, atomic_op.action_type)[0],
            poststates=_atomic_state_predicates(atomic_op.env_name, atomic_op.action_type)[1],
        )

    for skill in skills:
        graph.add_node(
            skill.skill_id,
            node_type="skill",
            env_name=skill.env_name,
            task_type=skill.task_type,
            task_subtype=skill.task_subtype,
            name=skill.name,
            title=skill.title,
            principle=skill.principle,
            when_to_apply=skill.when_to_apply,
            page_stage=skill.page_stage,
            constraint_tags=skill.constraint_tags,
            prestates=skill.prestates,
            poststates=skill.poststates,
            query_examples=skill.query_examples,
            action_examples=skill.action_examples,
            description=skill.description,
            support=skill.support,
            skill_kind=skill.skill_kind,
            failure_modes=skill.failure_modes,
            examples=skill.examples,
            action_signature=skill.action_signature,
            arg_candidates=skill.arg_candidates,
            core_ops=skill.core_ops,
            support_ops=skill.support_ops,
            recovery_ops=skill.recovery_ops,
        )
        for index, op_id in enumerate(skill.core_ops):
            if op_id not in op_id_to_atomic:
                continue
            add_typed_edge(graph, skill.skill_id, op_id, "decomposes_to", order=index)

    for edge_spec in skill_edge_specs or []:
        src = edge_spec.get("source")
        dst = edge_spec.get("target")
        edge_type = edge_spec.get("edge_type")
        if src not in graph or dst not in graph or not edge_type:
            continue
        add_typed_edge(
            graph,
            src,
            dst,
            confidence=float(edge_spec.get("confidence", 0.0) or 0.0),
            count=int(edge_spec.get("count", 0) or 0),
            edge_type=edge_type,
        )

    return graph


def serialize_graph(graph: nx.DiGraph) -> Dict:
    payload = json_graph.node_link_data(graph, edges="links")
    payload.pop("directed", None)
    payload.pop("multigraph", None)
    if not payload.get("graph"):
        payload.pop("graph", None)
    return payload


def deserialize_graph(payload: Dict) -> nx.DiGraph:
    graph_payload = dict(payload)
    graph_payload.setdefault("directed", True)
    graph_payload.setdefault("multigraph", False)
    graph_payload.setdefault("graph", {})
    return json_graph.node_link_graph(graph_payload, edges="links")
