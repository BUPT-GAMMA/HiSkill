import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Dict, List

from omegaconf import OmegaConf


CODE_ROOT = Path(__file__).resolve().parent
BUNDLE_ROOT = CODE_ROOT.parent
RESOURCE_ROOT = BUNDLE_ROOT / "resources"
DATA_ROOT = RESOURCE_ROOT / "data"
ENVS_ROOT = RESOURCE_ROOT / "envs"
OUTPUT_ROOT = BUNDLE_ROOT / "outputs"
ALFWORLD_ENV_ROOT = ENVS_ROOT / "alfworld"

for path in (ALFWORLD_ENV_ROOT, BUNDLE_ROOT, CODE_ROOT):
    sys.path.insert(0, str(path))

from resources.agent_system.environments.env_manager import AlfWorldEnvironmentManager
from resources.envs.alfworld import alfworld_projection, build_alfworld_envs
from resources.envs.alfworld.envs import get_environment, load_config_file
from skillgraph.atomic_extractor import canonicalize_action_string, infer_alfworld_task_type, parse_alfworld_goal
from skillgraph.builder import build_alfworld_skill_graph_artifacts
from skillgraph.executor import SkillGraphAgent
from skillgraph.llm_api import OpenAILLM
from skillgraph.skill_graph import deserialize_graph
from skillgraph.storage import load_json


ALFWORLD_TASK_TYPES = ("Pick", "Pick2", "Look", "Heat", "Cool", "Clean")


def count_visible_target_instances(observation: str, target_object: str) -> int:
    target_object = canonicalize_action_string(target_object)
    if not observation or not target_object:
        return 0
    normalized_observation = canonicalize_action_string(observation)
    return len(re.findall(rf"\b{re.escape(target_object)}\b", normalized_observation))


def _visible_slot_counts(observation: str, task_context: Dict[str, str]) -> Dict[str, int]:
    normalized_observation = canonicalize_action_string(observation)
    if not normalized_observation:
        return {}
    counts = {}
    for slot_key, slot_value in task_context.items():
        if slot_key not in {"target_object", "target_receptacle", "toggle_object"} and not slot_key.endswith("_tool"):
            continue
        normalized_value = canonicalize_action_string(slot_value)
        if not normalized_value:
            continue
        count = len(re.findall(rf"\b{re.escape(normalized_value)}\b", normalized_observation))
        if count > 0:
            counts[slot_key] = count
    return counts


def update_visible_slot_locations(task_state: Dict, observation: str) -> None:
    raw_location = str(task_state.get("current_location_raw", "") or "").lower().strip()
    if not raw_location:
        return
    visible_counts = _visible_slot_counts(observation, task_state.get("task_context", {}) or {})
    if not visible_counts:
        return
    slot_locations = task_state.setdefault("visible_slot_locations", {})
    for slot_key, count in visible_counts.items():
        location_counts = slot_locations.setdefault(slot_key, {})
        location_counts[raw_location] = max(int(location_counts.get(raw_location, 0) or 0), int(count))


def _alfworld_slot_matches(expected: str, actual: str) -> bool:
    expected_norm = canonicalize_action_string(expected)
    actual_norm = canonicalize_action_string(actual)
    if not expected_norm:
        return True
    if not actual_norm:
        return False
    if expected_norm == actual_norm:
        return True
    if re.search(r"\b\d+\b", expected_norm):
        return expected_norm in actual_norm
    expected_base = re.sub(r"\b\d+\b", " ", expected_norm)
    expected_base = re.sub(r"\s+", " ", expected_base).strip()
    actual_base = re.sub(r"\b\d+\b", " ", actual_norm)
    actual_base = re.sub(r"\s+", " ", actual_base).strip()
    if expected_base and expected_base == actual_base:
        return True
    return expected_norm in actual_norm or (expected_base and expected_base in actual_norm)


def build_env_config(args: argparse.Namespace):
    return OmegaConf.create(
        {
            "env": {
                "env_name": "alfworld/AlfredTWEnv",
                "seed": args.seed,
                "max_steps": args.max_steps,
                "history_length": 0,
                "alfworld": {
                    "eval_dataset": args.eval_dataset,
                },
            },
            "data": {
                "train_batch_size": args.env_num,
                "val_batch_size": args.env_num,
            },
        }
    )


def build_env_manager(args: argparse.Namespace, config, assigned_game_files_per_worker=None):
    alf_config_path = ALFWORLD_ENV_ROOT / "configs" / "config_tw.yaml"
    env_kwargs = {
        "eval_dataset": args.eval_dataset,
        "ray_local_mode": args.ray_local_mode,
        "use_local_workers": True,
    }
    if assigned_game_files_per_worker is not None:
        env_kwargs["assigned_game_files_per_worker"] = assigned_game_files_per_worker
    resources_per_worker = {"num_cpus": args.num_cpus_per_env_worker, "num_gpus": 0.0}
    envs = build_alfworld_envs(
        str(alf_config_path),
        seed=args.seed,
        env_num=config.data.train_batch_size,
        group_n=1,
        is_train=False,
        env_kwargs=env_kwargs,
        resources_per_worker=resources_per_worker,
    )
    return AlfWorldEnvironmentManager(envs, alfworld_projection, config)


def load_eval_game_files(args: argparse.Namespace) -> List[str]:
    alf_config_path = ALFWORLD_ENV_ROOT / "configs" / "config_tw.yaml"
    config = load_config_file(str(alf_config_path))
    env_type = config["env"]["type"]
    base_env = get_environment(env_type)(config, train_eval=args.eval_dataset)
    return list(base_env.game_files)


def chunk_list(items: List[str], chunk_size: int) -> List[List[str]]:
    return [items[index:index + chunk_size] for index in range(0, len(items), chunk_size)]


def infer_alfworld_subtask_label(task_name_or_gamefile: str, task_description: str = "") -> str:
    task_type = infer_alfworld_task_type(f"{task_name_or_gamefile or ''} {task_description or ''}")
    return task_type if task_type in ALFWORLD_TASK_TYPES else "Other"


def episode_subtask_label(episode: Dict) -> str:
    task_type = str(episode.get("task_type", "") or "")
    if task_type in ALFWORLD_TASK_TYPES:
        return task_type
    return "Other"


def summarize_results(episodes: List[Dict]) -> Dict[str, float]:
    success = [episode["won"] for episode in episodes]
    summary = {"All": sum(success) / len(success) if success else 0.0}
    for label in ALFWORLD_TASK_TYPES:
        task_success = [episode["won"] for episode in episodes if episode_subtask_label(episode) == label]
        summary[label] = sum(task_success) / len(task_success) if task_success else 0.0
    return summary


def _resolve_run_path(path_str: str) -> Path:
    path = Path(path_str)
    return path if path.is_absolute() else BUNDLE_ROOT / path


def _build_runtime_llm(args: argparse.Namespace, cache_name: str) -> OpenAILLM:
    graph_dir = _resolve_run_path(args.graph_output_dir)
    return OpenAILLM(
        api_key=args.openai_key,
        api_base=args.openai_api_base,
        model_name=args.model_name,
        cache_path=str(graph_dir / cache_name),
    )


def run_chunk(
    args: argparse.Namespace,
    graph_agent: SkillGraphAgent,
    game_file_chunk: List[str],
    env_manager=None,
):
    if not game_file_chunk:
        return []
    owns_env_manager = env_manager is None
    active_env_num = len(game_file_chunk)
    if owns_env_manager:
        config = build_env_config(args)
        config.data.train_batch_size = active_env_num
        assigned_game_files = [[game_file] for game_file in game_file_chunk]
        env_manager = build_env_manager(args, config, assigned_game_files_per_worker=assigned_game_files)
    else:
        total_env_num = int(env_manager.config.data.train_batch_size)
        if active_env_num > total_env_num:
            raise ValueError(f"game_file_chunk size {active_env_num} exceeds initialized env_num {total_env_num}")
        pad_value = game_file_chunk[-1]
        assigned_game_files = [[game_file] for game_file in game_file_chunk] + [[pad_value]] * (total_env_num - active_env_num)
        if hasattr(env_manager.envs, "set_assigned_game_files"):
            env_manager.envs.set_assigned_game_files(assigned_game_files)
    try:
        obs, infos = env_manager.reset({})
        env_num = len(obs["anchor"])
        env_dones = [False] * env_num
        for env_idx in range(active_env_num, env_num):
            env_dones[env_idx] = True
        last_infos = list(infos)
        task_states = []
        completed_episodes = [None for _ in range(env_num)]

        def build_episode_record(env_idx: int, last_info: Dict) -> Dict:
            gamefile = str(last_info.get("extra.gamefile") or "")
            return {
                "task_type": infer_alfworld_subtask_label(gamefile, env_manager.tasks[env_idx]),
                "won": bool(last_info.get("won", False)),
            }

        def mark_episode_complete(env_idx: int, last_info: Dict) -> None:
            if env_idx >= active_env_num or completed_episodes[env_idx] is not None:
                return
            episode = build_episode_record(env_idx, last_info)
            completed_episodes[env_idx] = episode

        for env_idx in range(env_num):
            if env_idx >= active_env_num:
                task_states.append({})
                continue
            task_description = env_manager.tasks[env_idx]
            plan = graph_agent.plan(task_description, obs["anchor"][env_idx])
            task_states.append(
                {
                    "plan": plan["plan"],
                    "selected_skill_ids": plan.get("selected_skill_ids", []),
                    "retrieved_skill_ids": plan.get("retrieved_skills", []),
                    "retrieved_atomic_ops": plan.get("retrieved_atomic_ops", []),
                    "subgraph_node_ids": plan.get("subgraph_node_ids", []),
                    "subgraph_edges": plan.get("subgraph_edges", []),
                    "subgraph_stats": plan.get("subgraph_stats", {}),
                    "cursor": 0,
                    "task_type": plan["task_type"],
                    "task_context": parse_alfworld_goal(task_description),
                    "visited_sources": [],
                    "visited_locations": [],
                    "visited_locations_raw": [],
                    "opened_receptacles": [],
                    "opened_receptacles_raw": [],
                    "current_location": "",
                    "current_location_raw": "",
                    "step_count": 0,
                    "used_toggle": False,
                    "toggle_step": -1,
                    "target_acquired_step": -1,
                    "processed_count": 0,
                    "delivered_count": 0,
                    "holding_target": False,
                    "selected_target_location_raw": "",
                    "known_target_sources": {},
                    "recent_actions": [],
                    "recent_decisions": [],
                    "recent_observations": [],
                }
            )

        for _ in range(args.max_steps):
            actions = []
            raw_actions = []
            decisions = []
            for env_idx in range(env_num):
                if env_dones[env_idx]:
                    raw_actions.append("look")
                    actions.append("<think>done</think><action>look</action>")
                    decisions.append({"decision_type": "done", "candidate": None})
                    continue
                decision = graph_agent.choose_action(
                    task_description=env_manager.tasks[env_idx],
                    observation=obs["anchor"][env_idx],
                    admissible_actions=env_manager.envs.get_admissible_commands[env_idx],
                    plan_state=task_states[env_idx],
                )
                raw_actions.append(decision["action"])
                actions.append(f"<think>follow the HiSkill policy</think><action>{decision['action']}</action>")
                decisions.append(decision)

            next_obs, _rewards, dones, infos = env_manager.step(actions)
            for env_idx in range(env_num):
                if env_dones[env_idx]:
                    continue
                last_infos[env_idx] = infos[env_idx]
                decision = decisions[env_idx]
                task_state = task_states[env_idx]
                task_context = task_state["task_context"]
                raw_action = raw_actions[env_idx].lower()
                is_action_valid = bool(infos[env_idx].get("is_action_valid", True))

                if is_action_valid and decision.get("advance_to_cursor") is not None:
                    task_state["cursor"] = max(task_state["cursor"], decision["advance_to_cursor"])
                elif is_action_valid and decision.get("candidate") is not None and decision["decision_type"] == "graph_match":
                    task_state["cursor"] = task_state["cursor"] + 1

                if decision.get("searched_source"):
                    if decision["searched_source"] not in task_state["visited_sources"]:
                        task_state["visited_sources"].append(decision["searched_source"])

                if raw_action.startswith("go to ") and is_action_valid:
                    raw_location = raw_action[len("go to "):].strip()
                    location = canonicalize_action_string(raw_location)
                    task_state["current_location"] = location
                    task_state["current_location_raw"] = raw_location
                    if decision["decision_type"] == "state_go_target_container" and not task_state["selected_target_location_raw"]:
                        task_state["selected_target_location_raw"] = raw_location
                    if location not in task_state["visited_locations"]:
                        task_state["visited_locations"].append(location)
                    if raw_location not in task_state["visited_locations_raw"]:
                        task_state["visited_locations_raw"].append(raw_location)
                    task_state["known_target_sources"][raw_location] = count_visible_target_instances(
                        next_obs["anchor"][env_idx],
                        task_context.get("target_object", ""),
                    )
                    update_visible_slot_locations(task_state, next_obs["anchor"][env_idx])
                elif raw_action.startswith("take ") and " from " in raw_action and is_action_valid:
                    raw_source = raw_action.split(" from ", 1)[1].strip()
                    source = canonicalize_action_string(raw_source)
                    task_state["current_location"] = source
                    task_state["current_location_raw"] = raw_source
                    if task_context.get("target_object") and task_context["target_object"] in raw_action:
                        task_state["holding_target"] = True
                        task_state["target_acquired_step"] = task_state.get("step_count", 0)
                        remaining = int(task_state["known_target_sources"].get(raw_source, 0))
                        task_state["known_target_sources"][raw_source] = max(0, remaining - 1)
                elif raw_action.startswith("open ") and is_action_valid:
                    raw_receptacle = raw_action[len("open "):].strip()
                    receptacle = canonicalize_action_string(raw_receptacle)
                    task_state["current_location"] = receptacle
                    task_state["current_location_raw"] = raw_receptacle
                    if receptacle not in task_state["opened_receptacles"]:
                        task_state["opened_receptacles"].append(receptacle)
                    if raw_receptacle not in task_state["opened_receptacles_raw"]:
                        task_state["opened_receptacles_raw"].append(raw_receptacle)
                    task_state["known_target_sources"][raw_receptacle] = count_visible_target_instances(
                        next_obs["anchor"][env_idx],
                        task_context.get("target_object", ""),
                    )
                    update_visible_slot_locations(task_state, next_obs["anchor"][env_idx])
                elif raw_action.startswith("close ") and is_action_valid:
                    raw_receptacle = raw_action[len("close "):].strip()
                    receptacle = canonicalize_action_string(raw_receptacle)
                    task_state["opened_receptacles"] = [
                        item for item in task_state["opened_receptacles"] if item != receptacle
                    ]
                    task_state["opened_receptacles_raw"] = [
                        item for item in task_state["opened_receptacles_raw"] if item != raw_receptacle
                    ]

                if raw_action.startswith("use ") and is_action_valid:
                    task_states[env_idx]["used_toggle"] = True
                    task_states[env_idx]["toggle_step"] = task_state.get("step_count", 0)
                if is_action_valid and any(raw_action.startswith(prefix) for prefix in ["heat ", "cool ", "clean "]):
                    task_state["processed_count"] = max(task_state["processed_count"], 1)
                if is_action_valid and raw_action.startswith("move ") and " to " in raw_action:
                    raw_destination = raw_action.split(" to ", 1)[1].strip()
                    destination = canonicalize_action_string(raw_destination)
                    if task_context.get("target_object") and task_context["target_object"] in raw_action:
                        if task_context.get("target_receptacle") and _alfworld_slot_matches(task_context["target_receptacle"], destination):
                            task_state["delivered_count"] += 1
                        task_state["current_location"] = destination
                        task_state["current_location_raw"] = raw_destination
                        if not task_state["selected_target_location_raw"]:
                            task_state["selected_target_location_raw"] = raw_destination
                        task_state["holding_target"] = False
                task_state["recent_actions"].append(raw_action)
                task_state["recent_actions"] = task_state["recent_actions"][-8:]
                task_state["recent_decisions"].append(decision["decision_type"])
                task_state["recent_decisions"] = task_state["recent_decisions"][-8:]
                task_state["recent_observations"].append(next_obs["anchor"][env_idx])
                task_state["recent_observations"] = task_state["recent_observations"][-8:]
                task_state["step_count"] += 1
                if dones[env_idx]:
                    env_dones[env_idx] = True
                    mark_episode_complete(env_idx, infos[env_idx])
            obs = next_obs
            if all(env_dones):
                break

        for env_idx in range(active_env_num):
            if completed_episodes[env_idx] is None:
                mark_episode_complete(env_idx, last_infos[env_idx])
        return [episode for episode in completed_episodes[:active_env_num] if episode is not None]
    finally:
        if owns_env_manager:
            env_manager.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--openai_key", default=os.environ.get("OPENAI_KEY", ""))
    parser.add_argument("--openai_api_base", default=os.environ.get("OPENAI_API_BASE", ""))
    parser.add_argument("--model_name", default=os.environ.get("GPT_MODEL", "gpt-3.5-turbo"))
    parser.add_argument("--graph_output_dir", default=str(OUTPUT_ROOT / "graphs" / "alfworld_graph"))
    parser.add_argument("--eval_dataset", choices=["eval_in_distribution", "eval_out_of_distribution"], default="eval_in_distribution")
    parser.add_argument("--env_num", type=int, default=4)
    parser.add_argument("--max_steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num_cpus_per_env_worker", type=float, default=0.1)
    parser.add_argument("--top_k_skills", type=int, default=6)
    parser.add_argument("--disable_llm_abstraction", action="store_true")
    parser.add_argument("--ray_local_mode", action="store_true")
    parser.add_argument("--max_llm_fallback_per_episode", type=int, default=2)
    parser.add_argument("--max_grounded_llm_calls_per_episode", type=int, default=3)
    parser.add_argument(
        "--grounded_llm_policy",
        choices=["auto", "llm", "strict", "direct"],
        default="llm",
        help="ALFWorld final action grounding policy. Default llm makes the retrieved graph/state candidates go through the LLM grounder.",
    )
    args = parser.parse_args()
    memory_paths = [
        str(DATA_ROOT / "alfworld" / "generated_memories_alfworld.json"),
    ]

    graph_output_dir = _resolve_run_path(args.graph_output_dir)

    artifact_path = graph_output_dir / "skill_graph_artifacts.json"
    if artifact_path.exists():
        graph_artifacts = load_json(str(artifact_path))
    else:
        graph_artifacts = build_alfworld_skill_graph_artifacts(
            memory_paths=memory_paths,
            output_dir=str(graph_output_dir),
            api_key=args.openai_key,
            api_base=args.openai_api_base,
            model_name=args.model_name,
            use_llm_skill_abstraction=not args.disable_llm_abstraction,
        )
    graph = deserialize_graph(graph_artifacts["graph"])
    llm = _build_runtime_llm(args, "runtime_llm_cache.json")
    graph_agent = SkillGraphAgent(
        graph=graph,
        llm=llm,
        top_k_skills=args.top_k_skills,
        max_llm_fallback_per_episode=args.max_llm_fallback_per_episode,
        max_grounded_llm_calls_per_episode=args.max_grounded_llm_calls_per_episode,
        grounded_llm_policy=args.grounded_llm_policy,
        use_graph_edges=True,
    )

    game_files = load_eval_game_files(args)
    chunks = chunk_list(game_files, args.env_num)

    all_episodes = []
    for game_file_chunk in chunks:
        episodes = run_chunk(args, graph_agent, game_file_chunk, env_manager=None)
        all_episodes.extend(episodes)
        graph_agent.flush_cache()

    summary = {"summary": summarize_results(all_episodes)}

    graph_agent.flush_cache()

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
