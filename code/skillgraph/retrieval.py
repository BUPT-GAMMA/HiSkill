import math
import re
from collections import Counter
from typing import Callable, Dict, List, Optional

import networkx as nx

from .atomic_extractor import (
    infer_alfworld_task_type,
    infer_scienceworld_task_subtype,
    infer_scienceworld_task_type,
    infer_webshop_task_type,
    parse_alfworld_goal,
    parse_scienceworld_goal,
    parse_webshop_goal,
)
from .llm_api import OpenAILLM
from .skill_graph import edge_attr, edge_has_type


def _scienceworld_node_subtype(node_data: Dict) -> str:
    subtype = str(node_data.get("task_subtype", "") or "").strip()
    if subtype:
        return subtype
    examples = node_data.get("examples", []) or []
    counts: Dict[str, int] = {}
    for example in examples[:6]:
        inferred = infer_scienceworld_task_subtype(str(example))
        if inferred:
            counts[inferred] = counts.get(inferred, 0) + 1
    if counts:
        return sorted(counts.items(), key=lambda item: (-item[1], item[0]))[0][0]
    text_blob = " ".join(
        [
            str(node_data.get("name", "")),
            str(node_data.get("description", "")),
            str(node_data.get("principle", "")),
        ]
    )
    return infer_scienceworld_task_subtype(text_blob)


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", str(text).lower())


def _char_ngrams(text: str, n: int = 3) -> set[str]:
    compact = " ".join(_tokenize(text))
    if len(compact) < n:
        return {compact} if compact else set()
    return {compact[idx:idx + n] for idx in range(0, len(compact) - n + 1)}


def _char_overlap(query: str, text: str) -> float:
    left = _char_ngrams(query)
    right = _char_ngrams(text)
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def lexical_overlap(query: str, text: str) -> float:
    left = set(_tokenize(query))
    right = set(_tokenize(text))
    if not left or not right:
        return 0.0
    token_score = len(left & right) / len(left | right)
    char_score = _char_overlap(query, text)
    return 0.7 * token_score + 0.3 * char_score


def _signal_match(left: str, right: str) -> float:
    return 1.0 if left and right and left == right else 0.0


def _generic_node_score(signals: List[float], base: float = 0.0) -> float:
    return float(base) + sum(float(signal or 0.0) for signal in signals)


def _flatten_mapping(mapping: Dict) -> List[str]:
    outputs = []
    for key, value in (mapping or {}).items():
        if isinstance(value, dict):
            outputs.append(str(key))
            for inner_key, inner_value in value.items():
                outputs.append(str(inner_key))
                if isinstance(inner_value, list):
                    outputs.extend(str(item) for item in inner_value)
                elif inner_value:
                    outputs.append(str(inner_value))
        elif isinstance(value, list):
            outputs.append(str(key))
            outputs.extend(str(item) for item in value)
        elif value:
            outputs.extend([str(key), str(value)])
    return outputs


def _ordered_unique_segments(parts: List[str]) -> List[str]:
    outputs = []
    seen = set()
    for part in parts:
        normalized = " ".join(str(part or "").split()).strip()
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        outputs.append(normalized)
    return outputs


def _node_retrieval_document(node_data: Dict) -> str:
    if node_data.get("node_type") == "atomic":
        return " ".join(
            _ordered_unique_segments([
                str(node_data.get("action_type", "")),
                str(node_data.get("normalized_action", "")),
                " ".join(node_data.get("prestates", []) or []),
                " ".join(node_data.get("poststates", []) or []),
                " ".join(_flatten_mapping(node_data.get("args", {}) or {})),
            ])
        ).strip()

    return " ".join(
        _ordered_unique_segments([
            str(node_data.get("name", "")),
            str(node_data.get("title", "")),
            str(node_data.get("principle", "")),
            str(node_data.get("when_to_apply", "")),
            str(node_data.get("description", "")),
            str(node_data.get("page_stage", "")),
            " ".join(node_data.get("constraint_tags", []) or []),
            " ".join(node_data.get("prestates", []) or []),
            " ".join(node_data.get("poststates", []) or []),
            " ".join(node_data.get("failure_modes", []) or []),
            " ".join(node_data.get("examples", [])[:4]) if isinstance(node_data.get("examples", []), list) else "",
            " ".join(node_data.get("query_examples", [])[:4]) if isinstance(node_data.get("query_examples", []), list) else "",
            " ".join(node_data.get("action_examples", [])[:6]) if isinstance(node_data.get("action_examples", []), list) else "",
            " ".join(node_data.get("action_signature", []) or []),
            " ".join(_flatten_mapping(node_data.get("arg_candidates", {}) or {})),
        ])
    ).strip()


def _graph_bm25_stats(graph: nx.DiGraph) -> Dict:
    cache = graph.graph.get("_retrieval_bm25_cache")
    if cache:
        return cache
    term_freqs: Dict[str, Counter] = {}
    doc_lens: Dict[str, int] = {}
    doc_freq = Counter()
    total_len = 0
    docs = 0
    for node_id, node_data in graph.nodes(data=True):
        text = _node_retrieval_document(node_data)
        tokens = _tokenize(text)
        tf = Counter(tokens)
        term_freqs[node_id] = tf
        doc_lens[node_id] = sum(tf.values())
        if tf:
            docs += 1
            total_len += doc_lens[node_id]
        for token in tf:
            doc_freq[token] += 1
    cache = {
        "term_freqs": term_freqs,
        "doc_lens": doc_lens,
        "doc_freq": dict(doc_freq),
        "docs": docs,
        "avgdl": (total_len / docs) if docs else 1.0,
    }
    graph.graph["_retrieval_bm25_cache"] = cache
    return cache


def bm25_score(query: str, graph: nx.DiGraph, node_id: str, k1: float = 1.5, b: float = 0.75) -> float:
    stats = _graph_bm25_stats(graph)
    tf = stats["term_freqs"].get(node_id, Counter())
    if not tf:
        return 0.0
    doc_len = stats["doc_lens"].get(node_id, 0)
    avgdl = max(1.0, float(stats["avgdl"]))
    num_docs = max(1, int(stats["docs"]))
    query_terms = Counter(_tokenize(query))
    score = 0.0
    for term, query_count in query_terms.items():
        freq = tf.get(term, 0)
        if freq <= 0:
            continue
        df = stats["doc_freq"].get(term, 0)
        idf = math.log(1.0 + ((num_docs - df + 0.5) / (df + 0.5)))
        denom = freq + k1 * (1.0 - b + b * (doc_len / avgdl))
        score += query_count * idf * ((freq * (k1 + 1.0)) / max(1e-6, denom))
    return score


def _normalize_scores(raw_scores: Dict[str, float]) -> Dict[str, float]:
    if not raw_scores:
        return {}
    values = list(raw_scores.values())
    max_value = max(values)
    min_value = min(values)
    if abs(max_value - min_value) < 1e-8:
        fill = 1.0 if max_value > 0 else 0.0
        return {node_id: fill for node_id in raw_scores}
    return {
        node_id: (float(score) - min_value) / (max_value - min_value)
        for node_id, score in raw_scores.items()
    }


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


def _dense_scores_for_candidates(
    graph: nx.DiGraph,
    candidate_ids: List[str],
    query_text: str,
    embedding_client: Optional[OpenAILLM],
) -> Dict[str, float]:
    if not candidate_ids or not query_text.strip() or embedding_client is None or not embedding_client.has_embeddings():
        return {}

    model_name = embedding_client.embedding_model_name
    node_cache = graph.graph.setdefault("_retrieval_node_embedding_cache", {})
    model_cache = node_cache.setdefault(model_name, {})
    missing_ids = [node_id for node_id in candidate_ids if node_id not in model_cache]
    if missing_ids:
        vectors = embedding_client.embed_texts([_node_retrieval_document(graph.nodes[node_id]) for node_id in missing_ids])
        for node_id, vector in zip(missing_ids, vectors):
            model_cache[node_id] = vector

    query_cache = graph.graph.setdefault("_retrieval_query_embedding_cache", {})
    query_key = (model_name, query_text)
    if query_key not in query_cache:
        query_cache[query_key] = embedding_client.embed_texts([query_text])[0]
    query_vector = query_cache.get(query_key, [])
    if not query_vector:
        return {}

    return {node_id: _cosine_similarity(query_vector, model_cache.get(node_id, [])) for node_id in candidate_ids}


def _skill_sparse_score(query_text: str, graph: nx.DiGraph, node_id: str, node_data: Dict) -> float:
    return bm25_score(query_text, graph, node_id) + 0.2 * _char_overlap(query_text, _node_retrieval_document(node_data))


def _atomic_sparse_score(query_text: str, graph: nx.DiGraph, node_id: str, node_data: Dict) -> float:
    return bm25_score(query_text, graph, node_id) + 0.15 * _char_overlap(query_text, _node_retrieval_document(node_data))


def _state_alignment_bonus(current_observation: str, node_data: Dict) -> float:
    if not current_observation:
        return 0.0
    condition_text = " ".join(
        [
            str(node_data.get("when_to_apply", "")),
            " ".join(node_data.get("prestates", []) or []),
            " ".join(node_data.get("poststates", []) or []),
        ]
    )
    if not condition_text.strip():
        return 0.0
    return 0.35 * lexical_overlap(current_observation, condition_text)


def _finalize_retrieval(
    graph: nx.DiGraph,
    skill_scores: Dict[str, float],
    atomic_scores: Dict[str, float],
    skill_sparse_norm: Dict[str, float],
    skill_dense_norm: Dict[str, float],
    atomic_sparse_norm: Dict[str, float],
    top_k_skills: int,
    top_k_atomic: int,
) -> Dict[str, List[Dict]]:
    sorted_skills = sorted(skill_scores.items(), key=lambda item: item[1], reverse=True)[:top_k_skills]
    sorted_atomic = sorted(atomic_scores.items(), key=lambda item: item[1], reverse=True)[:top_k_atomic]
    skills = [
        graph.nodes[node_id]
        | {
            "node_id": node_id,
            "retrieval_score": float(score),
            "retrieval_rank": rank,
            "sparse_score": float(skill_sparse_norm.get(node_id, 0.0)),
            "dense_score": float(skill_dense_norm.get(node_id, 0.0)),
        }
        for rank, (node_id, score) in enumerate(sorted_skills)
    ]
    atomic = [
        graph.nodes[node_id]
        | {
            "node_id": node_id,
            "retrieval_score": float(score),
            "retrieval_rank": rank,
            "sparse_score": float(atomic_sparse_norm.get(node_id, 0.0)),
        }
        for rank, (node_id, score) in enumerate(sorted_atomic)
    ]
    return {"skills": skills, "atomic_ops": atomic}


def _node_payload(
    graph: nx.DiGraph,
    node_id: str,
    retrieval_rank: int,
    retrieval_score: float,
    skill_sparse_norm: Dict[str, float],
    skill_dense_norm: Dict[str, float],
    atomic_sparse_norm: Dict[str, float],
) -> Dict:
    node = dict(graph.nodes[node_id])
    payload = {
        "node_id": node_id,
        "retrieval_score": float(retrieval_score),
        "retrieval_rank": int(retrieval_rank),
    }
    if node.get("node_type") == "skill":
        payload["sparse_score"] = float(skill_sparse_norm.get(node_id, 0.0))
        payload["dense_score"] = float(skill_dense_norm.get(node_id, 0.0))
    else:
        payload["sparse_score"] = float(atomic_sparse_norm.get(node_id, 0.0))
    return node | payload


def _state_compatible(node_data: Dict, current_state: set[str]) -> bool:
    if not current_state:
        return True
    prestates = set(node_data.get("prestates", []) or [])
    poststates = set(node_data.get("poststates", []) or [])
    if not prestates and not poststates:
        return True
    if prestates & current_state:
        return True
    if poststates & current_state:
        return True
    return False


def _neighbor_candidates(
    graph: nx.DiGraph,
    source_id: str,
    edge_type: str,
    node_type: Optional[str] = None,
    direction: str = "out",
    current_state: Optional[set[str]] = None,
) -> List[tuple[str, float]]:
    current_state = current_state or set()
    outputs = []
    iterator = graph.out_edges(source_id, data=True) if direction == "out" else graph.in_edges(source_id, data=True)
    for src, dst, edge_data in iterator:
        if not edge_has_type(edge_data, edge_type):
            continue
        neighbor_id = dst if direction == "out" else src
        neighbor = graph.nodes[neighbor_id]
        if node_type and neighbor.get("node_type") != node_type:
            continue
        if not _state_compatible(neighbor, current_state):
            continue
        confidence = float(edge_attr(edge_data, edge_type, "confidence", 0.0) or 0.0)
        count = float(edge_attr(edge_data, edge_type, "count", 0) or 0.0)
        outputs.append((neighbor_id, confidence + 0.05 * count))
    outputs.sort(key=lambda item: item[1], reverse=True)
    return outputs


def _induced_edges(graph: nx.DiGraph, node_ids: set[str]) -> List[Dict]:
    edges = []
    for src, dst, edge_data in graph.edges(data=True):
        if src in node_ids and dst in node_ids:
            edges.append(
                {
                    "source": src,
                    "target": dst,
                    "edge_type": edge_data.get("edge_type"),
                    "edge_types": list(edge_data.get("edge_types") or []),
                    "edge_attrs_by_type": dict(edge_data.get("edge_attrs_by_type") or {}),
                }
            )
    return edges


def _subgraph_size_stats(
    graph: nx.DiGraph,
    seed_skill_ids: List[str],
    seed_atomic_ids: List[str],
    expanded_node_ids: set[str],
    subgraph_edges: List[Dict],
) -> Dict[str, int]:
    expanded_skill_nodes = 0
    expanded_atomic_nodes = 0
    for node_id in expanded_node_ids:
        node_type = graph.nodes[node_id].get("node_type") if node_id in graph.nodes else ""
        if node_type == "skill":
            expanded_skill_nodes += 1
        elif node_type == "atomic":
            expanded_atomic_nodes += 1
    seed_node_ids = set(seed_skill_ids) | set(seed_atomic_ids)
    return {
        "seed_skill_nodes": len(seed_skill_ids),
        "seed_atomic_nodes": len(seed_atomic_ids),
        "seed_total_nodes": len(seed_node_ids),
        "expanded_skill_nodes": expanded_skill_nodes,
        "expanded_atomic_nodes": expanded_atomic_nodes,
        "expanded_total_nodes": len(expanded_node_ids),
        "expanded_edges": len(subgraph_edges),
    }


def _hydrate_retrieval_subgraph(
    graph: nx.DiGraph,
    seed_skill_scores: Dict[str, float],
    seed_atomic_scores: Dict[str, float],
    skill_sparse_norm: Dict[str, float],
    skill_dense_norm: Dict[str, float],
    atomic_sparse_norm: Dict[str, float],
    top_k_skills: int,
    top_k_atomic: int,
    current_state: Optional[set[str]] = None,
    follow_budget: int = 2,
    comp_budget: int = 2,
    support_budget: int = 2,
    recover_budget: int = 2,
    global_skill_budget: int = 12,
    global_atomic_budget: int = 18,
    allowed_skill_ids: Optional[set[str]] = None,
    allowed_atomic_ids: Optional[set[str]] = None,
) -> Dict[str, List[Dict]]:
    current_state = current_state or set()
    allowed_skill_ids = allowed_skill_ids or set(seed_skill_scores.keys())
    allowed_atomic_ids = allowed_atomic_ids or set(seed_atomic_scores.keys())
    sorted_seed_skills = sorted(seed_skill_scores.items(), key=lambda item: item[1], reverse=True)[:top_k_skills]
    sorted_seed_atomic = sorted(seed_atomic_scores.items(), key=lambda item: item[1], reverse=True)[:top_k_atomic]
    selected_skill_ids = [node_id for node_id, _ in sorted_seed_skills]
    selected_atomic_ids = [node_id for node_id, _ in sorted_seed_atomic]
    seed_skill_ids = list(selected_skill_ids)
    seed_atomic_ids = list(selected_atomic_ids)

    skill_rank = {node_id: rank for rank, (node_id, _) in enumerate(sorted_seed_skills)}
    atomic_rank = {node_id: rank for rank, (node_id, _) in enumerate(sorted_seed_atomic)}
    skill_score_map = dict(sorted_seed_skills)
    atomic_score_map = dict(sorted_seed_atomic)

    for skill_id in list(selected_skill_ids):
        if skill_id not in graph:
            continue
        for _, dst, edge_data in graph.out_edges(skill_id, data=True):
            if graph.nodes[dst].get("node_type") == "atomic" and edge_has_type(edge_data, "decomposes_to"):
                if allowed_atomic_ids and dst not in allowed_atomic_ids:
                    continue
                if dst not in atomic_rank:
                    atomic_rank[dst] = len(atomic_rank)
                    atomic_score_map[dst] = skill_score_map.get(skill_id, 0.0) * 0.9
                    selected_atomic_ids.append(dst)

    for skill_id in list(selected_skill_ids):
        for neighbor_id, bonus in _neighbor_candidates(graph, skill_id, "can_follow", node_type="skill", current_state=current_state)[:follow_budget]:
            if allowed_skill_ids and neighbor_id not in allowed_skill_ids:
                continue
            if neighbor_id not in skill_rank:
                skill_rank[neighbor_id] = len(skill_rank)
                skill_score_map[neighbor_id] = skill_score_map.get(skill_id, 0.0) + bonus
                selected_skill_ids.append(neighbor_id)
        for neighbor_id, bonus in _neighbor_candidates(graph, skill_id, "compatible_with", node_type="skill", current_state=current_state)[:comp_budget]:
            if allowed_skill_ids and neighbor_id not in allowed_skill_ids:
                continue
            if neighbor_id not in skill_rank:
                skill_rank[neighbor_id] = len(skill_rank)
                skill_score_map[neighbor_id] = skill_score_map.get(skill_id, 0.0) + bonus
                selected_skill_ids.append(neighbor_id)
        for neighbor_id, bonus in _neighbor_candidates(graph, skill_id, "supports", node_type="atomic", direction="out", current_state=current_state)[:support_budget]:
            if allowed_atomic_ids and neighbor_id not in allowed_atomic_ids:
                continue
            if neighbor_id not in atomic_rank:
                atomic_rank[neighbor_id] = len(atomic_rank)
                atomic_score_map[neighbor_id] = skill_score_map.get(skill_id, 0.0) + bonus
                selected_atomic_ids.append(neighbor_id)
        for neighbor_id, bonus in _neighbor_candidates(graph, skill_id, "supports", node_type="atomic", direction="in", current_state=current_state)[:support_budget]:
            if allowed_atomic_ids and neighbor_id not in allowed_atomic_ids:
                continue
            if neighbor_id not in atomic_rank:
                atomic_rank[neighbor_id] = len(atomic_rank)
                atomic_score_map[neighbor_id] = skill_score_map.get(skill_id, 0.0) + bonus
                selected_atomic_ids.append(neighbor_id)
        for neighbor_id, bonus in _neighbor_candidates(graph, skill_id, "recovers_with", node_type=None, current_state=current_state)[:recover_budget]:
            neighbor = graph.nodes[neighbor_id]
            if neighbor.get("node_type") == "skill":
                if allowed_skill_ids and neighbor_id not in allowed_skill_ids:
                    continue
                if neighbor_id not in skill_rank:
                    skill_rank[neighbor_id] = len(skill_rank)
                    skill_score_map[neighbor_id] = skill_score_map.get(skill_id, 0.0) + bonus
                    selected_skill_ids.append(neighbor_id)
            else:
                if allowed_atomic_ids and neighbor_id not in allowed_atomic_ids:
                    continue
                if neighbor_id not in atomic_rank:
                    atomic_rank[neighbor_id] = len(atomic_rank)
                    atomic_score_map[neighbor_id] = skill_score_map.get(skill_id, 0.0) + bonus
                    selected_atomic_ids.append(neighbor_id)

    for atomic_id in list(selected_atomic_ids):
        for neighbor_id, bonus in _neighbor_candidates(graph, atomic_id, "can_follow", node_type="atomic", current_state=current_state)[:follow_budget]:
            if allowed_atomic_ids and neighbor_id not in allowed_atomic_ids:
                continue
            if neighbor_id not in atomic_rank:
                atomic_rank[neighbor_id] = len(atomic_rank)
                atomic_score_map[neighbor_id] = atomic_score_map.get(atomic_id, 0.0) + bonus
                selected_atomic_ids.append(neighbor_id)
        for neighbor_id, bonus in _neighbor_candidates(graph, atomic_id, "recovers_with", node_type=None, current_state=current_state)[:recover_budget]:
            neighbor = graph.nodes[neighbor_id]
            if neighbor.get("node_type") == "skill":
                if allowed_skill_ids and neighbor_id not in allowed_skill_ids:
                    continue
                if neighbor_id not in skill_rank:
                    skill_rank[neighbor_id] = len(skill_rank)
                    skill_score_map[neighbor_id] = atomic_score_map.get(atomic_id, 0.0) + bonus
                    selected_skill_ids.append(neighbor_id)
            else:
                if allowed_atomic_ids and neighbor_id not in allowed_atomic_ids:
                    continue
                if neighbor_id not in atomic_rank:
                    atomic_rank[neighbor_id] = len(atomic_rank)
                    atomic_score_map[neighbor_id] = atomic_score_map.get(atomic_id, 0.0) + bonus
                    selected_atomic_ids.append(neighbor_id)

    selected_skill_ids = sorted(
        list(dict.fromkeys(selected_skill_ids)),
        key=lambda node_id: (-skill_score_map.get(node_id, 0.0), skill_rank.get(node_id, 10**6)),
    )[:global_skill_budget]
    selected_atomic_ids = sorted(
        list(dict.fromkeys(selected_atomic_ids)),
        key=lambda node_id: (-atomic_score_map.get(node_id, 0.0), atomic_rank.get(node_id, 10**6)),
    )[:global_atomic_budget]

    skills = [
        _node_payload(
            graph,
            node_id,
            skill_rank.get(node_id, rank),
            skill_score_map.get(node_id, 0.0),
            skill_sparse_norm,
            skill_dense_norm,
            atomic_sparse_norm,
        )
        for rank, node_id in enumerate(selected_skill_ids)
    ]
    atomic = [
        _node_payload(
            graph,
            node_id,
            atomic_rank.get(node_id, rank),
            atomic_score_map.get(node_id, 0.0),
            skill_sparse_norm,
            skill_dense_norm,
            atomic_sparse_norm,
        )
        for rank, node_id in enumerate(selected_atomic_ids)
    ]
    node_ids = set(selected_skill_ids) | set(selected_atomic_ids)
    subgraph_edges = _induced_edges(graph, node_ids)
    return {
        "skills": skills,
        "atomic_ops": atomic,
        "subgraph_node_ids": sorted(node_ids),
        "subgraph_edges": subgraph_edges,
        "subgraph_stats": _subgraph_size_stats(
            graph=graph,
            seed_skill_ids=seed_skill_ids,
            seed_atomic_ids=seed_atomic_ids,
            expanded_node_ids=node_ids,
            subgraph_edges=subgraph_edges,
        ),
    }


def _normalized_retrieval_components(
    graph: nx.DiGraph,
    raw_skill_sparse: Dict[str, float],
    raw_atomic_sparse: Dict[str, float],
    query_text: str,
    top_k_skills: int,
    embedding_client: Optional[OpenAILLM],
    dense_candidate_floor: int,
) -> tuple[Dict[str, float], Dict[str, float], Dict[str, float]]:
    raw_skill_dense = _dense_scores_for_candidates(
        graph,
        [node_id for node_id, _ in sorted(raw_skill_sparse.items(), key=lambda item: item[1], reverse=True)[: max(dense_candidate_floor, top_k_skills * 3)]],
        query_text,
        embedding_client,
    )
    return (
        _normalize_scores(raw_skill_sparse),
        _normalize_scores(raw_skill_dense),
        _normalize_scores(raw_atomic_sparse),
    )


def _finalize_retrieval_payload(
    graph: nx.DiGraph,
    skill_scores: Dict[str, float],
    atomic_scores: Dict[str, float],
    skill_sparse_norm: Dict[str, float],
    skill_dense_norm: Dict[str, float],
    atomic_sparse_norm: Dict[str, float],
    top_k_skills: int,
    top_k_atomic: int,
    use_graph_edges: bool,
    current_state: Optional[set[str]] = None,
) -> Dict:
    if not use_graph_edges:
        return _finalize_retrieval(
            graph,
            skill_scores,
            atomic_scores,
            skill_sparse_norm,
            skill_dense_norm,
            atomic_sparse_norm,
            top_k_skills,
            top_k_atomic,
        )
    return _hydrate_retrieval_subgraph(
        graph,
        skill_scores,
        atomic_scores,
        skill_sparse_norm,
        skill_dense_norm,
        atomic_sparse_norm,
        top_k_skills,
        top_k_atomic,
        current_state=current_state,
        allowed_skill_ids=set(skill_scores.keys()),
        allowed_atomic_ids=set(atomic_scores.keys()),
    )


def _collect_raw_sparse_scores(
    graph: nx.DiGraph,
    query_text: str,
    task_description: str,
    skill_filter: Callable[[Dict], bool],
    atomic_filter: Optional[Callable[[Dict], bool]] = None,
    atomic_query_text: Optional[str] = None,
) -> tuple[Dict[str, float], Dict[str, float]]:
    raw_skill_sparse: Dict[str, float] = {}
    raw_atomic_sparse: Dict[str, float] = {}
    atomic_filter = atomic_filter or (lambda node_data: True)
    atomic_query = atomic_query_text if atomic_query_text is not None else task_description
    for node_id, node_data in graph.nodes(data=True):
        node_type = node_data.get("node_type")
        if node_type == "skill":
            if not _filter_accepts(skill_filter, node_id, node_data):
                continue
            raw_skill_sparse[node_id] = _skill_sparse_score(query_text or task_description, graph, node_id, node_data)
        elif node_type == "atomic":
            if not _filter_accepts(atomic_filter, node_id, node_data):
                continue
            raw_atomic_sparse[node_id] = _atomic_sparse_score(atomic_query, graph, node_id, node_data)
    return raw_skill_sparse, raw_atomic_sparse


def _filter_accepts(filter_fn: Callable, node_id: str, node_data: Dict) -> bool:
    try:
        return bool(filter_fn(node_id, node_data))
    except TypeError:
        return bool(filter_fn(node_data))


def _task_related_atomic_ids(graph: nx.DiGraph, skill_filter: Callable[[Dict], bool]) -> set[str]:
    atomic_ids: set[str] = set()
    for skill_id, node_data in graph.nodes(data=True):
        if node_data.get("node_type") != "skill" or not skill_filter(node_data):
            continue
        atomic_ids.update(op_id for op_id in node_data.get("core_ops", []) if op_id in graph.nodes)
        atomic_ids.update(op_id for op_id in node_data.get("support_ops", []) if op_id in graph.nodes)
        atomic_ids.update(op_id for op_id in node_data.get("recovery_ops", []) if op_id in graph.nodes)
        for _, dst, edge_data in graph.out_edges(skill_id, data=True):
            if graph.nodes[dst].get("node_type") == "atomic" and any(
                edge_has_type(edge_data, edge_type) for edge_type in {"decomposes_to", "supports", "recovers_with"}
            ):
                atomic_ids.add(dst)
        for src, _, edge_data in graph.in_edges(skill_id, data=True):
            if graph.nodes[src].get("node_type") == "atomic" and edge_has_type(edge_data, "supports"):
                atomic_ids.add(src)
    return atomic_ids


def _score_retrieval_nodes(
    graph: nx.DiGraph,
    skill_filter: Callable[[Dict], bool],
    atomic_filter: Callable[[Dict], bool],
    skill_score_fn: Callable[[str, Dict], float],
    atomic_score_fn: Callable[[str, Dict], float],
) -> tuple[Dict[str, float], Dict[str, float]]:
    skill_scores: Dict[str, float] = {}
    atomic_scores: Dict[str, float] = {}
    for node_id, node_data in graph.nodes(data=True):
        node_type = node_data.get("node_type")
        if node_type == "skill":
            if not _filter_accepts(skill_filter, node_id, node_data):
                continue
            skill_scores[node_id] = skill_score_fn(node_id, node_data)
        elif node_type == "atomic":
            if not _filter_accepts(atomic_filter, node_id, node_data):
                continue
            atomic_scores[node_id] = atomic_score_fn(node_id, node_data)
    return skill_scores, atomic_scores


def infer_webshop_page_stage_from_observation(observation: str) -> str:
    lowered = (observation or "").lower()
    if "buy now" in lowered or "price:" in lowered:
        return "detail"
    if "total results:" in lowered:
        return "result"
    if lowered.strip() in {"search", "'search'"}:
        return "search"
    return "mixed"


WEBSHOP_STAGE_FEATURES = {
    "search": ("has_search_bar",),
    "result": ("results_available",),
    "detail": ("detail_open",),
}
WEBSHOP_STAGE_ACTION_TYPES = {
    "search": {"search"},
    "result": {"click_product"},
    "detail": {"select_size", "select_color", "inspect", "buy"},
}
WEBSHOP_VARIANT_ACTION_TYPES = {
    "size": "select_size",
    "color": "select_color",
}


def infer_webshop_state_features(task_context: Dict, observation: str) -> set[str]:
    features = set()
    stage = infer_webshop_page_stage_from_observation(observation)
    features.add(f"stage={stage}")
    lowered = (observation or "").lower()
    features.update(WEBSHOP_STAGE_FEATURES.get(stage, ()))
    if stage == "detail":
        if "buy now" in lowered:
            features.add("buy_candidate")
        if task_context.get("size") or task_context.get("color"):
            features.add("variant_sensitive")
    return features


def _webshop_constraint_slots(task_context: Dict) -> set[str]:
    slots = set()
    for key, value in (task_context or {}).items():
        if key in {"query", "product_phrase", "task_type"}:
            continue
        if key == "attribute_constraints" and isinstance(value, dict):
            for attr_key, attr_value in value.items():
                if attr_value:
                    slots.add(f"attr:{attr_key}")
            continue
        if isinstance(value, (list, tuple, set)):
            if any(value):
                slots.add(key)
            continue
        if value:
            slots.add(key)
    return slots


def _webshop_skeleton_arg_bonus(node_data: Dict, task_context: Dict, page_stage: str) -> float:
    args = node_data.get("args", {}) or {}
    node_phase = args.get("phase", "")
    node_slots = {slot for slot in str(args.get("constraint_slots", "")).split("+") if slot and slot != "none"}
    task_slots = _webshop_constraint_slots(task_context)
    slot_overlap = (len(node_slots & task_slots) / max(1, len(node_slots | task_slots))) if node_slots and task_slots else 0.0
    phase_score = 0.0
    if page_stage != "mixed":
        if node_phase == page_stage:
            phase_score = 0.8
        elif node_phase not in {"", "mixed", page_stage}:
            phase_score = -0.25
    components = [
        1.0 if args.get("task_type") and args.get("task_type") == task_context.get("task_type") else 0.0,
        phase_score,
        0.9 * slot_overlap,
    ]
    return sum(components)


def retrieve_relevant_nodes(
    graph: nx.DiGraph,
    task_description: str,
    current_observation: str = "",
    top_k_skills: int = 6,
    top_k_atomic: int = 6,
    use_graph_edges: bool = True,
    embedding_client: Optional[OpenAILLM] = None,
) -> Dict:
    task_type = infer_alfworld_task_type(task_description)
    task_context = parse_alfworld_goal(task_description)
    target_object = task_context.get("target_object", "")
    target_receptacle = task_context.get("target_receptacle", "")
    query_text = "\n".join(part for part in [task_description, current_observation[:400]] if part)
    skill_filter = lambda node_data: node_data.get("task_type") == task_type
    task_atomic_ids = _task_related_atomic_ids(graph, skill_filter)
    atomic_filter = lambda node_id, node_data: not task_atomic_ids or node_id in task_atomic_ids

    raw_skill_sparse, raw_atomic_sparse = _collect_raw_sparse_scores(
        graph=graph,
        query_text=query_text,
        task_description=task_description,
        skill_filter=skill_filter,
        atomic_filter=atomic_filter,
    )

    skill_sparse_norm, skill_dense_norm, atomic_sparse_norm = _normalized_retrieval_components(
        graph=graph,
        raw_skill_sparse=raw_skill_sparse,
        raw_atomic_sparse=raw_atomic_sparse,
        query_text=query_text or task_description,
        top_k_skills=top_k_skills,
        embedding_client=embedding_client,
        dense_candidate_floor=8,
    )

    def _alfworld_skill_score(node_id: str, node_data: Dict) -> float:
        score = 5.0
        score += 1.35 * skill_sparse_norm.get(node_id, 0.0)
        score += 0.55 * skill_dense_norm.get(node_id, 0.0)
        score += _state_alignment_bonus(current_observation, node_data)
        if target_object and target_object in node_data.get("arg_candidates", {}).get("source_by_object", {}):
            score += 2.0
        if target_receptacle and target_receptacle in " ".join(node_data.get("examples", [])).lower():
            score += 0.5
        if node_data.get("skill_kind") == "full":
            score += 0.5
        elif node_data.get("skill_kind") == "canonical":
            score += 0.1
        score += node_data.get("support", 0) / 10.0
        return score

    def _alfworld_atomic_score(node_id: str, node_data: Dict) -> float:
        score = 0.9 * atomic_sparse_norm.get(node_id, 0.0)
        args_text = " ".join(node_data.get("args", {}).values()).lower()
        if target_object and target_object in args_text:
            score += 1.0
        if target_receptacle and target_receptacle in args_text:
            score += 0.5
        return score

    skill_scores, atomic_scores = _score_retrieval_nodes(
        graph=graph,
        skill_filter=skill_filter,
        atomic_filter=atomic_filter,
        skill_score_fn=_alfworld_skill_score,
        atomic_score_fn=_alfworld_atomic_score,
    )

    payload = _finalize_retrieval_payload(
        graph=graph,
        skill_scores=skill_scores,
        atomic_scores=atomic_scores,
        skill_sparse_norm=skill_sparse_norm,
        skill_dense_norm=skill_dense_norm,
        atomic_sparse_norm=atomic_sparse_norm,
        top_k_skills=top_k_skills,
        top_k_atomic=top_k_atomic,
        use_graph_edges=use_graph_edges,
        current_state=set(),
    )
    return {
        "task_type": task_type,
        "task_context": task_context,
        "skills": payload["skills"],
        "atomic_ops": payload["atomic_ops"],
        "subgraph_node_ids": payload.get("subgraph_node_ids", []),
        "subgraph_edges": payload.get("subgraph_edges", []),
        "subgraph_stats": payload.get("subgraph_stats", {}),
    }


def retrieve_relevant_nodes_webshop(
    graph: nx.DiGraph,
    task_description: str,
    current_observation: str = "",
    top_k_skills: int = 6,
    top_k_atomic: int = 6,
    use_graph_edges: bool = True,
    task_context_override: Dict | None = None,
    embedding_client: Optional[OpenAILLM] = None,
) -> Dict:
    task_context = dict(task_context_override) if task_context_override else parse_webshop_goal(task_description)
    task_type = task_context.get("task_type") or infer_webshop_task_type(task_description)
    query = task_context.get("query", "")
    size = task_context.get("size", "")
    color = task_context.get("color", "")
    page_stage = infer_webshop_page_stage_from_observation(current_observation)
    current_state = infer_webshop_state_features(task_context, current_observation)
    required_terms = task_context.get("required_terms", [])
    attr_keys = [key for key in task_context.get("attribute_constraints", {}).keys() if key not in {"size", "color"}]
    query_text = "\n".join(part for part in [task_description, query, current_observation[:500], " ".join(required_terms[:6])] if part)
    skill_filter = lambda node_data: node_data.get("task_type") == task_type
    task_atomic_ids = _task_related_atomic_ids(graph, skill_filter)
    atomic_filter = lambda node_id, node_data: not task_atomic_ids or node_id in task_atomic_ids

    raw_skill_sparse, raw_atomic_sparse = _collect_raw_sparse_scores(
        graph=graph,
        query_text=query_text,
        task_description=task_description,
        skill_filter=skill_filter,
        atomic_filter=atomic_filter,
    )

    skill_sparse_norm, skill_dense_norm, atomic_sparse_norm = _normalized_retrieval_components(
        graph=graph,
        raw_skill_sparse=raw_skill_sparse,
        raw_atomic_sparse=raw_atomic_sparse,
        query_text=query_text or task_description,
        top_k_skills=top_k_skills,
        embedding_client=embedding_client,
        dense_candidate_floor=8,
    )

    def _webshop_stage_score(node_stage: str) -> float:
        if page_stage == "mixed":
            return 0.0
        if node_stage == page_stage:
            return 1.5
        if node_stage == "mixed":
            return 0.5
        return -0.4

    def _webshop_constraint_tag_score(tags: set[str]) -> float:
        constraint_matches = [
            bool(size and "size" in tags),
            bool(color and "color" in tags),
            bool(task_context.get("price_upper") and "price" in tags),
            bool(attr_keys and any(key in tags for key in attr_keys)),
        ]
        evidence_match = bool(required_terms and ({"feature", "hidden_specs"} & tags))
        return 0.3 * sum(constraint_matches) + (0.4 if evidence_match else 0.0)

    def _webshop_skill_kind_score(kind: str) -> float:
        return {"full": 0.5, "canonical": 0.1}.get(kind, 0.0)

    def _webshop_skill_score(node_id: str, node_data: Dict) -> float:
        node_stage = node_data.get("page_stage", "mixed")
        node_states = set(node_data.get("prestates", []) or [])
        state_score = 0.8 * (len(node_states & current_state) / max(1, len(node_states))) if node_states and current_state else 0.0
        examples_text = " ".join(node_data.get("examples", [])).lower()
        tags = set(node_data.get("constraint_tags", []))
        query_examples = " ".join(node_data.get("query_examples", [])[:4]) if isinstance(node_data.get("query_examples", []), list) else ""
        components = [
            5.0,
            1.30 * skill_sparse_norm.get(node_id, 0.0),
            0.55 * skill_dense_norm.get(node_id, 0.0),
            _state_alignment_bonus(current_observation, node_data),
            _webshop_stage_score(node_stage),
            state_score,
            0.5 * float(bool(size and size in examples_text)),
            0.5 * float(bool(color and color in examples_text)),
            0.8 * lexical_overlap(current_observation, node_data.get("when_to_apply", "")) if current_observation else 0.0,
            _webshop_constraint_tag_score(tags),
            _webshop_skill_kind_score(node_data.get("skill_kind", "")),
            0.5 * lexical_overlap(query, query_examples) if query and query_examples else 0.0,
            node_data.get("support", 0) / 10.0,
        ]
        return sum(components)

    def _webshop_atomic_score(node_id: str, node_data: Dict) -> float:
        action_type = node_data.get("action_type", "")
        components = [
            0.9 * atomic_sparse_norm.get(node_id, 0.0),
            _webshop_skeleton_arg_bonus(node_data, task_context, page_stage),
            0.4 * float(action_type in WEBSHOP_STAGE_ACTION_TYPES.get(page_stage, set())),
            0.4 * float(bool(size) and action_type == WEBSHOP_VARIANT_ACTION_TYPES["size"]),
            0.4 * float(bool(color) and action_type == WEBSHOP_VARIANT_ACTION_TYPES["color"]),
        ]
        return sum(components)

    skill_scores, atomic_scores = _score_retrieval_nodes(
        graph=graph,
        skill_filter=skill_filter,
        atomic_filter=atomic_filter,
        skill_score_fn=_webshop_skill_score,
        atomic_score_fn=_webshop_atomic_score,
    )

    payload = _finalize_retrieval_payload(
        graph=graph,
        skill_scores=skill_scores,
        atomic_scores=atomic_scores,
        skill_sparse_norm=skill_sparse_norm,
        skill_dense_norm=skill_dense_norm,
        atomic_sparse_norm=atomic_sparse_norm,
        top_k_skills=top_k_skills,
        top_k_atomic=top_k_atomic,
        use_graph_edges=use_graph_edges,
        current_state=current_state,
    )
    return {
        "task_type": task_type,
        "task_context": task_context,
        "skills": payload["skills"],
        "atomic_ops": payload["atomic_ops"],
        "subgraph_node_ids": payload.get("subgraph_node_ids", []),
        "subgraph_edges": payload.get("subgraph_edges", []),
        "subgraph_stats": payload.get("subgraph_stats", {}),
    }


def retrieve_relevant_nodes_scienceworld(
    graph: nx.DiGraph,
    task_description: str,
    current_observation: str = "",
    top_k_skills: int = 6,
    top_k_atomic: int = 8,
    use_graph_edges: bool = True,
    embedding_client: Optional[OpenAILLM] = None,
) -> Dict:
    task_context = parse_scienceworld_goal(task_description)
    task_type = task_context.get("task_type") or infer_scienceworld_task_type(task_description)
    task_subtype = task_context.get("task_subtype") or infer_scienceworld_task_subtype(task_description)
    task_context_text = " ".join(str(value) for value in task_context.values() if isinstance(value, str) and value)
    query_text = "\n".join(part for part in [task_description, current_observation[:500]] if part)
    skill_filter = lambda node_data: node_data.get("task_type", "") in {task_type, "scienceworld_general"}
    task_atomic_ids = _task_related_atomic_ids(graph, skill_filter)
    atomic_filter = lambda node_id, node_data: not task_atomic_ids or node_id in task_atomic_ids

    raw_skill_sparse, raw_atomic_sparse = _collect_raw_sparse_scores(
        graph=graph,
        query_text=query_text,
        task_description=task_description,
        skill_filter=skill_filter,
        atomic_filter=atomic_filter,
    )

    skill_sparse_norm, skill_dense_norm, atomic_sparse_norm = _normalized_retrieval_components(
        graph=graph,
        raw_skill_sparse=raw_skill_sparse,
        raw_atomic_sparse=raw_atomic_sparse,
        query_text=query_text or task_description,
        top_k_skills=top_k_skills,
        embedding_client=embedding_client,
        dense_candidate_floor=10,
    )

    def _scienceworld_skill_score(node_id: str, node_data: Dict) -> float:
        node_task_type = node_data.get("task_type", "")
        node_subtype = _scienceworld_node_subtype(node_data)
        text_blob = _node_retrieval_document(node_data).lower()
        action_len = len(node_data.get("core_ops", []) or node_data.get("action_signature", []) or [])
        return _generic_node_score(
            [
                1.15 * skill_sparse_norm.get(node_id, 0.0),
                0.45 * skill_dense_norm.get(node_id, 0.0),
                _state_alignment_bonus(current_observation, node_data),
                2.0 * _signal_match(node_task_type, task_type),
                0.3 * float(node_task_type == "scienceworld_general"),
                3.0 * _signal_match(node_subtype, task_subtype),
                lexical_overlap(task_context_text, text_blob),
                min(1.4, 0.35 * action_len) if action_len >= 3 else 0.0,
                min(1.0, float(node_data.get("support", 0) or 0) / 80.0),
            ],
            base=4.0,
        )

    def _scienceworld_atomic_score(node_id: str, node_data: Dict) -> float:
        args_text = " ".join(node_data.get("args", {}).values()).lower()
        return _generic_node_score([
            0.9 * atomic_sparse_norm.get(node_id, 0.0),
            0.8 * lexical_overlap(task_context_text, args_text),
        ])

    skill_scores, atomic_scores = _score_retrieval_nodes(
        graph=graph,
        skill_filter=skill_filter,
        atomic_filter=atomic_filter,
        skill_score_fn=_scienceworld_skill_score,
        atomic_score_fn=_scienceworld_atomic_score,
    )

    payload = _finalize_retrieval_payload(
        graph=graph,
        skill_scores=skill_scores,
        atomic_scores=atomic_scores,
        skill_sparse_norm=skill_sparse_norm,
        skill_dense_norm=skill_dense_norm,
        atomic_sparse_norm=atomic_sparse_norm,
        top_k_skills=top_k_skills,
        top_k_atomic=top_k_atomic,
        use_graph_edges=use_graph_edges,
        current_state=set(),
    )
    return {
        "task_type": task_type,
        "task_subtype": task_subtype,
        "task_context": task_context,
        "skills": payload["skills"],
        "atomic_ops": payload["atomic_ops"],
        "subgraph_node_ids": payload.get("subgraph_node_ids", []),
        "subgraph_edges": payload.get("subgraph_edges", []),
        "subgraph_stats": payload.get("subgraph_stats", {}),
    }
