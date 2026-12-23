import os
from pathlib import Path

from .llm_api import OpenAILLM
from .skill_discovery import (
    discover_alfworld_skills,
    discover_scienceworld_skills,
    discover_webshop_skills,
    load_alfworld_seed_trajectories,
    load_scienceworld_seed_trajectories,
    load_webshop_seed_trajectories,
)
from .skill_graph import build_unified_skill_graph, serialize_graph
from .storage import save_json


def build_alfworld_skill_graph_artifacts(
    memory_paths,
    output_dir: str,
    api_key: str = "",
    api_base: str = "",
    model_name: str = "gpt-3.5-turbo",
    use_llm_skill_abstraction: bool = True,
):
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    grouped_trajectories = load_alfworld_seed_trajectories(memory_paths)
    llm = None
    if use_llm_skill_abstraction or api_key or os.environ.get("OPENAI_KEY") or os.environ.get("OPENAI_API_KEY"):
        llm = OpenAILLM(
            api_key=api_key,
            api_base=api_base,
            model_name=model_name,
            cache_path=str(output_root / "llm_cache.json"),
        )

    atomic_ops, skills, edge_specs = discover_alfworld_skills(
        grouped_trajectories["success"],
        failure_trajectories=grouped_trajectories["failure"],
        llm=llm,
        use_llm_skill_abstraction=use_llm_skill_abstraction,
    )
    graph = build_unified_skill_graph(atomic_ops, skills, skill_edge_specs=edge_specs)

    payload = {
        "metadata": {
            "env_name": "alfworld",
            "num_success_trajectories": len(grouped_trajectories["success"]),
            "num_failure_trajectories": len(grouped_trajectories["failure"]),
            "num_atomic_ops": len(atomic_ops),
            "num_skills": len(skills),
        },
        "graph": serialize_graph(graph),
    }
    save_json(payload, str(output_root / "skill_graph_artifacts.json"))
    if llm is not None:
        llm.flush_cache()
    return payload


def build_webshop_skill_graph_artifacts(
    memory_paths,
    output_dir: str,
    api_key: str = "",
    api_base: str = "",
    model_name: str = "gpt-3.5-turbo",
    use_llm_skill_abstraction: bool = True,
):
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    grouped_trajectories = load_webshop_seed_trajectories(memory_paths)
    llm = None
    if use_llm_skill_abstraction or api_key or os.environ.get("OPENAI_KEY") or os.environ.get("OPENAI_API_KEY"):
        llm = OpenAILLM(
            api_key=api_key,
            api_base=api_base,
            model_name=model_name,
            cache_path=str(output_root / "llm_cache.json"),
        )

    atomic_ops, skills, edge_specs = discover_webshop_skills(
        grouped_trajectories["success"],
        failure_trajectories=grouped_trajectories["failure"],
        llm=llm,
        use_llm_skill_abstraction=use_llm_skill_abstraction,
    )
    graph = build_unified_skill_graph(atomic_ops, skills, skill_edge_specs=edge_specs)

    payload = {
        "metadata": {
            "env_name": "webshop",
            "num_success_trajectories": len(grouped_trajectories["success"]),
            "num_failure_trajectories": len(grouped_trajectories["failure"]),
            "num_atomic_ops": len(atomic_ops),
            "num_skills": len(skills),
        },
        "graph": serialize_graph(graph),
    }
    save_json(payload, str(output_root / "skill_graph_artifacts.json"))
    if llm is not None:
        llm.flush_cache()
    return payload


def build_scienceworld_skill_graph_artifacts(
    output_dir: str,
    memory_path: str,
    api_key: str = "",
    api_base: str = "",
    model_name: str = "gpt-3.5-turbo",
    use_llm_skill_abstraction: bool = True,
):
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    llm = None
    if use_llm_skill_abstraction or api_key or os.environ.get("OPENAI_KEY") or os.environ.get("OPENAI_API_KEY"):
        llm = OpenAILLM(
            api_key=api_key,
            api_base=api_base,
            model_name=model_name,
            cache_path=str(output_root / "llm_cache.json"),
        )
    grouped_trajectories = load_scienceworld_seed_trajectories(memory_path, llm=None)
    atomic_ops, skills, edge_specs = discover_scienceworld_skills(
        grouped_trajectories["success"],
        failure_trajectories=grouped_trajectories["failure"],
        llm=llm,
        use_llm_skill_abstraction=use_llm_skill_abstraction,
    )
    graph = build_unified_skill_graph(atomic_ops, skills, skill_edge_specs=edge_specs)

    payload = {
        "metadata": {
            "env_name": "scienceworld",
            "num_success_trajectories": len(grouped_trajectories["success"]),
            "num_failure_trajectories": len(grouped_trajectories["failure"]),
            "num_atomic_ops": len(atomic_ops),
            "num_skills": len(skills),
        },
        "graph": serialize_graph(graph),
    }
    save_json(payload, str(output_root / "skill_graph_artifacts.json"))
    if llm is not None:
        llm.flush_cache()
    return payload
