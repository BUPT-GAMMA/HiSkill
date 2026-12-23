import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
import sys
from copy import deepcopy
from pathlib import Path
from typing import Dict, List, Optional


CODE_ROOT = Path(__file__).resolve().parent
BUNDLE_ROOT = CODE_ROOT.parent
RESOURCE_ROOT = BUNDLE_ROOT / "resources"
DATA_ROOT = RESOURCE_ROOT / "data"
ENVS_ROOT = RESOURCE_ROOT / "envs"
OUTPUT_ROOT = BUNDLE_ROOT / "outputs"
SCIENCEWORLD_ROOT = Path(os.environ.get("SCIENCEWORLD_ROOT", "")).expanduser()
if not str(SCIENCEWORLD_ROOT):
    SCIENCEWORLD_ROOT = ENVS_ROOT / "ScienceWorld"

for path in (SCIENCEWORLD_ROOT, BUNDLE_ROOT, CODE_ROOT):
    if path and path.exists():
        sys.path.insert(0, str(path))
SCIENCEWORLD_TMP_ROOT = (BUNDLE_ROOT / "tmp" / "scienceworld_tmp").resolve()
SCIENCEWORLD_TMP_ROOT.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("TMPDIR", str(SCIENCEWORLD_TMP_ROOT))

try:
    from scienceworld import ScienceWorldEnv
except Exception:
    ScienceWorldEnv = None

from skillgraph.atomic_extractor import parse_scienceworld_goal
from skillgraph.builder import build_scienceworld_skill_graph_artifacts
from skillgraph.executor import ScienceWorldSkillGraphAgent
from skillgraph.llm_api import OpenAILLM
from skillgraph.skill_graph import deserialize_graph
from skillgraph.storage import load_json


def _resolve_path(base_root: Path, path_str: str) -> Path:
    path = Path(path_str)
    return path if path.is_absolute() else (base_root / path).resolve()


def _scienceworld_data_paths(args: argparse.Namespace) -> tuple[Path, Path]:
    data_root = _resolve_path(DATA_ROOT, args.scienceworld_data_dir)
    if not data_root.exists():
        raise FileNotFoundError(f"ScienceWorld data directory does not exist: {data_root}")
    split_file = data_root / ("valid_indices.json" if args.split == "dev" else "test_indices.json")
    max_steps_file = data_root / "max_steps.json"
    return split_file, max_steps_file


def _load_eval_indices(args: argparse.Namespace) -> List[List]:
    split_file, _ = _scienceworld_data_paths(args)
    if not split_file.exists():
        raise FileNotFoundError(f"ScienceWorld split file does not exist: {split_file}")
    indices = load_json(str(split_file))
    return list(enumerate(indices))


def _load_max_steps(args: argparse.Namespace) -> Dict[str, int]:
    _, max_steps_file = _scienceworld_data_paths(args)
    if not max_steps_file.exists():
        raise FileNotFoundError(f"ScienceWorld max-steps file does not exist: {max_steps_file}")
    return load_json(str(max_steps_file))


def get_env_score(env, info: Optional[Dict] = None) -> float:
    if hasattr(env, "lastStepScore"):
        return float(getattr(env, "lastStepScore", 0.0) or 0.0)
    info = info or {}
    return float(info.get("score", 0.0) or 0.0)


def summarize_results(episodes: List[Dict]) -> Dict[str, float]:
    done_flags = [bool(episode.get("done", False)) for episode in episodes]
    success_rate = sum(done_flags) / len(done_flags) if done_flags else 0.0
    scores = [
        abs(float(episode.get("best_score", episode.get("score", 0.0)) or 0.0)) / 100.0
        for episode in episodes
    ]
    return {
        "success_rate": success_rate,
        "score": (sum(scores) / len(scores)) if scores else 0.0,
    }


def _extract_valid_actions(env) -> List[str]:
    try:
        return [
            item.get("action", "")
            for item in env.get_valid_action_object_combinations_with_templates()
            if item.get("action", "")
        ]
    except Exception:
        return []


def _scienceworld_memory_path(args: argparse.Namespace) -> Path:
    return _resolve_path(DATA_ROOT, args.memory_path)

def _run_single_episode(
    args: argparse.Namespace,
    graph_artifacts: Dict,
    cache_path: Path,
    task_name: str,
    variation_idx: int,
    max_steps_lookup: Dict[str, int],
) -> Dict:
    if ScienceWorldEnv is None:
        raise ImportError(
            "ScienceWorld is not available. Clone it to resources/envs/ScienceWorld and run pip install -e ."
        )
    step_limit = args.max_steps or int(max_steps_lookup.get(task_name, 30))
    graph = deserialize_graph(deepcopy(graph_artifacts["graph"]))
    llm = OpenAILLM(
        api_key=args.openai_key,
        api_base=args.openai_api_base,
        model_name=args.model_name,
        cache_path=str(cache_path),
    )
    graph_agent = ScienceWorldSkillGraphAgent(
        graph=graph,
        llm=llm,
        top_k_skills=args.top_k_skills,
        max_llm_calls_per_episode=args.max_llm_calls_per_episode,
        use_graph_edges=True,
    )
    env = ScienceWorldEnv(taskName=None, serverPath=args.server_path or None, envStepLimit=step_limit)
    try:
        env.load(task_name, variation_idx, simplificationStr=args.simplification)
        observation, info = env.reset()
        valid_actions = _extract_valid_actions(env)
        task_query = env.get_task_description()
        task_description = f"[TaskName: {task_name}]\n{task_query}"
        plan = graph_agent.plan(task_description, observation)
        task_context = parse_scienceworld_goal(task_description, task_name=task_name)
        task_state = ScienceWorldSkillGraphAgent.initialize_plan_state(
            plan,
            task_context,
            observation,
            valid_actions,
        )

        best_score = 0.0
        done = False
        for _ in range(step_limit):
            decision = graph_agent.choose_action(task_description, observation, task_state)
            action = decision["action"]
            next_observation, _, done, info = env.step(action)
            current_score = abs(get_env_score(env, info))
            best_score = max(abs(best_score), current_score)
            valid_actions = _extract_valid_actions(env)
            ScienceWorldSkillGraphAgent.update_plan_state(
                plan_state=task_state,
                task_context=task_context,
                action=action,
                decision_type=decision["decision_type"],
                next_observation=next_observation,
                valid_actions=valid_actions,
                best_score=best_score,
                advance_to_cursor=decision.get("advance_to_cursor"),
            )
            observation = next_observation
            if done:
                break

        return {
            "won": bool(done),
            "done": bool(done),
            "score": best_score,
            "best_score": best_score,
        }
    finally:
        env.close()
        graph_agent.flush_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--openai_key", default=os.environ.get("OPENAI_KEY", ""))
    parser.add_argument("--openai_api_base", default=os.environ.get("OPENAI_API_BASE", ""))
    parser.add_argument("--model_name", default=os.environ.get("GPT_MODEL", "o3"))
    parser.add_argument("--memory_path", default=str(DATA_ROOT / "scienceworld" / "generated_memories_scienceworld.json"))
    parser.add_argument("--graph_output_dir", default=str(OUTPUT_ROOT / "graphs" / "scienceworld_graph"))
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--scienceworld_data_dir", default=str(DATA_ROOT / "scienceworld"))
    parser.add_argument("--simplification", default="easy")
    parser.add_argument("--server_path", default="")
    parser.add_argument("--top_k_skills", type=int, default=6)
    parser.add_argument("--max_llm_calls_per_episode", type=int, default=2)
    parser.add_argument("--max_steps", type=int, default=0)
    parser.add_argument("--max_workers", type=int, default=8)
    parser.add_argument("--disable_llm_abstraction", action="store_true")
    args = parser.parse_args()

    graph_output_dir = _resolve_path(BUNDLE_ROOT, args.graph_output_dir)
    memory_path = _scienceworld_memory_path(args)

    artifact_path = graph_output_dir / "skill_graph_artifacts.json"
    if artifact_path.exists():
        graph_artifacts = load_json(str(artifact_path))
    else:
        graph_artifacts = build_scienceworld_skill_graph_artifacts(
            output_dir=str(graph_output_dir),
            memory_path=str(memory_path),
            api_key=args.openai_key,
            api_base=args.openai_api_base,
            model_name=args.model_name,
            use_llm_skill_abstraction=not args.disable_llm_abstraction,
        )
    indices = _load_eval_indices(args)
    max_steps_lookup = _load_max_steps(args)
    all_episodes = []
    worker_count = max(1, int(args.max_workers))
    if worker_count == 1:
        cache_path = graph_output_dir / "runtime_llm_cache.json"
        for _, (task_name, variation_idx) in indices:
            episode = _run_single_episode(
                args,
                graph_artifacts,
                cache_path,
                task_name,
                int(variation_idx),
                max_steps_lookup,
            )
            all_episodes.append(episode)
    else:
        with ProcessPoolExecutor(max_workers=worker_count) as executor:
            future_map = {}
            for round_idx, (task_name, variation_idx) in indices:
                cache_path = graph_output_dir / f"runtime_llm_cache_worker_{round_idx}.json"
                future = executor.submit(
                    _run_single_episode,
                    args,
                    graph_artifacts,
                    cache_path,
                    task_name,
                    int(variation_idx),
                    max_steps_lookup,
                )
                future_map[future] = round_idx
            for future in as_completed(future_map):
                all_episodes.append(future.result())

    summary = summarize_results(all_episodes)

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
