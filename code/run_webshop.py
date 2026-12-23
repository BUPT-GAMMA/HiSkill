import argparse
import json
import os
import re
import sys
import warnings
from pathlib import Path
from typing import Dict, List

from omegaconf import OmegaConf


_SWIG_WARNING_TOKENS = ("SwigPyPacked", "SwigPyObject", "swigvarlink")
_ORIGINAL_SHOWWARNING = warnings.showwarning


def _showwarning_without_swig_noise(message, category, filename, lineno, file=None, line=None):
    if issubclass(category, DeprecationWarning) and any(token in str(message) for token in _SWIG_WARNING_TOKENS):
        return
    return _ORIGINAL_SHOWWARNING(message, category, filename, lineno, file=file, line=line)


warnings.showwarning = _showwarning_without_swig_noise
warnings.filterwarnings(
    "ignore",
    message=r"builtin type (SwigPyPacked|SwigPyObject|swigvarlink) has no (__)?module(__)? attribute",
    category=DeprecationWarning,
)

CODE_ROOT = Path(__file__).resolve().parent
BUNDLE_ROOT = CODE_ROOT.parent
RESOURCE_ROOT = BUNDLE_ROOT / "resources"
DATA_ROOT = RESOURCE_ROOT / "data"
ENVS_ROOT = RESOURCE_ROOT / "envs"
OUTPUT_ROOT = BUNDLE_ROOT / "outputs"
WEBSHOP_ENV_ROOT = ENVS_ROOT / "webshop"
WEBSHOP_ROOT = Path(os.environ.get("WEBSHOP_ROOT", "")).expanduser()
if not str(WEBSHOP_ROOT):
    WEBSHOP_ROOT = ENVS_ROOT / "WebShop"

for path in (WEBSHOP_ROOT, BUNDLE_ROOT, CODE_ROOT):
    if path and path.exists():
        sys.path.insert(0, str(path))

from resources.envs.webshop import build_webshop_envs, webshop_projection
from skillgraph.builder import build_webshop_skill_graph_artifacts
from skillgraph.executor import WebshopSkillGraphAgent, _normalize_webshop_option
from skillgraph.llm_api import OpenAILLM
from skillgraph.skill_graph import deserialize_graph
from skillgraph.storage import load_json


class LightweightWebshopEnvironmentManager:
    """Minimal WebShop manager for HiSkill eval without importing all env managers."""

    def __init__(self, envs, projection_f, config):
        self.envs = envs
        self.projection_f = projection_f
        self.config = config
        self.tasks: List[str] = []

    def reset(self, kwargs):
        del kwargs
        obs, infos = self.envs.reset()
        self.tasks = self.extract_task(obs)
        obs = self.format_obs(obs)
        return {"text": obs.copy(), "image": None, "anchor": obs.copy()}, infos

    def step(self, text_actions: List[str]):
        actions, valids = self.projection_f(text_actions)
        next_obs, rewards, dones, infos = self.envs.step(actions)
        next_obs = self.format_obs(next_obs)
        for idx, info in enumerate(infos):
            info["is_action_valid"] = valids[idx]
        return {"text": next_obs.copy(), "image": None, "anchor": next_obs.copy()}, rewards, dones, infos

    @staticmethod
    def extract_task(text_obs: List[str]) -> List[str]:
        tasks = []
        for obs in text_obs:
            parts = obs.split(" [SEP] ")
            if len(parts) > 2 and parts[1] == "Instruction:":
                tasks.append(parts[2])
            else:
                tasks.append(obs)
        return tasks

    def format_obs(self, text_obs: List[str]) -> List[str]:
        postprocess_text_obs = []
        for idx, obs in enumerate(text_obs):
            parts = obs.split(" [SEP] ")
            try:
                task = self.tasks[idx]
                task_index = parts.index(task)
                reformatted_obs = " [SEP] ".join(f"'{part}'" for part in parts[task_index + 1:])
            except Exception:
                reformatted_obs = obs
            postprocess_text_obs.append(reformatted_obs)
        return postprocess_text_obs

    def close(self):
        self.envs.close()


def _is_product_click(action: str) -> bool:
    action = (action or "").strip().lower()
    return bool(re.fullmatch(r"click\[b[0-9a-z]{9}\]", action))


def build_env_config(args: argparse.Namespace):
    return OmegaConf.create(
        {
            "env": {
                "env_name": "Webshop",
                "seed": args.seed,
                "max_steps": args.max_steps,
                "history_length": 0,
                "webshop": {
                    "use_small": args.use_small,
                    "human_goals": args.human_goals,
                },
            },
            "data": {
                "train_batch_size": args.env_num,
                "val_batch_size": args.env_num,
            },
        }
    )


def _resolve_data_paths(args: argparse.Namespace):
    file_override = os.environ.get("WEBSHOP_FILE_PATH", "").strip()
    attr_override = os.environ.get("WEBSHOP_ATTR_PATH", "").strip()
    if file_override or attr_override:
        if not file_override or not attr_override:
            raise ValueError("Set both WEBSHOP_FILE_PATH and WEBSHOP_ATTR_PATH, or set neither.")
        if not Path(file_override).exists() or not Path(attr_override).exists():
            raise FileNotFoundError("WebShop data override paths do not exist.")
        return file_override, attr_override

    data_root = WEBSHOP_ROOT / "data"
    if args.use_small:
        file_path = data_root / "items_shuffle_1000.json"
        attr_path = data_root / "items_ins_v2_1000.json"
    else:
        file_path = data_root / "items_shuffle.json"
        attr_path = data_root / "items_ins_v2.json"
    if not file_path.exists() or not attr_path.exists():
        raise FileNotFoundError("WebShop data not found. Clone WebShop to resources/envs/WebShop and run its setup, or set WEBSHOP_FILE_PATH and WEBSHOP_ATTR_PATH.")
    return str(file_path), str(attr_path)


def _load_catalog_entries(args: argparse.Namespace) -> List[Dict[str, str]]:
    file_path, attr_path = _resolve_data_paths(args)
    try:
        payload = load_json(file_path)
    except Exception:
        return []
    try:
        attr_payload = load_json(attr_path)
    except Exception:
        attr_payload = {}
    entries = []
    for item in payload:
        title = str(item.get("name") or item.get("title") or item.get("Title") or "").strip()
        if not title:
            continue
        asin = str(item.get("asin") or item.get("ASIN") or "").lower()
        attr_entry = attr_payload.get(asin.upper()) or attr_payload.get(asin) or {}
        entries.append(
            {
                "asin": asin,
                "title": title,
                "query": str(item.get("query") or ""),
                "category": str(item.get("category") or ""),
                "product_category": str(item.get("product_category") or ""),
                "attributes": list(attr_entry.get("attributes") or []),
                "instruction_attributes": list(attr_entry.get("instruction_attributes") or []),
                "price_text": str(item.get("pricing") or item.get("price") or ""),
                "customization_options": item.get("customization_options") or {},
            }
        )
    return entries


def build_env_manager(args: argparse.Namespace, config, assigned_goal_idxs_per_worker=None):
    file_path, attr_path = _resolve_data_paths(args)
    os.environ["WEBSHOP_FILE_PATH"] = file_path
    os.environ["WEBSHOP_ATTR_PATH"] = attr_path
    env_kwargs = {
        "observation_mode": "text",
        "num_products": 1000 if args.use_small else None,
        "human_goals": args.human_goals,
        "file_path": file_path,
        "attr_path": attr_path,
        "ray_local_mode": args.ray_local_mode,
        "use_local_workers": True,
        "eval_goal_prefix_limit": 500,
        "share_local_server": True,
    }
    if assigned_goal_idxs_per_worker is not None:
        env_kwargs["assigned_goal_idxs_per_worker"] = assigned_goal_idxs_per_worker
    resources_per_worker = {"num_cpus": args.num_cpus_per_env_worker, "num_gpus": 0.0}
    envs = build_webshop_envs(
        seed=args.seed,
        env_num=config.data.train_batch_size,
        group_n=1,
        is_train=False,
        env_kwargs=env_kwargs,
        resources_per_worker=resources_per_worker,
    )
    return LightweightWebshopEnvironmentManager(envs, webshop_projection, config)


def chunk_list(items: List[int], chunk_size: int) -> List[List[int]]:
    return [items[index:index + chunk_size] for index in range(0, len(items), chunk_size)]


def summarize_results(episodes: List[Dict]) -> Dict[str, float]:
    success = [episode["won"] for episode in episodes]
    scores = [episode["task_score"] for episode in episodes]
    return {
        "success_rate": sum(success) / len(success) if success else 0.0,
        "score": sum(scores) / len(scores) if scores else 0.0,
    }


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
    graph_agent: WebshopSkillGraphAgent,
    goal_chunk: List[int],
    env_manager=None,
):
    if not goal_chunk:
        return []
    owns_env_manager = env_manager is None
    active_env_num = len(goal_chunk)
    if owns_env_manager:
        config = build_env_config(args)
        config.data.train_batch_size = active_env_num
        env_manager = build_env_manager(args, config, assigned_goal_idxs_per_worker=goal_chunk)
    else:
        total_env_num = int(env_manager.config.data.train_batch_size)
        if active_env_num > total_env_num:
            raise ValueError(f"goal_chunk size {active_env_num} exceeds initialized env_num {total_env_num}")
        pad_value = goal_chunk[-1]
        assigned_goal_chunk = list(goal_chunk) + [pad_value] * (total_env_num - active_env_num)
        if hasattr(env_manager.envs, "set_assigned_goal_idxs"):
            env_manager.envs.set_assigned_goal_idxs(assigned_goal_chunk)
        else:
            env_manager.envs._assigned_goal_idxs = assigned_goal_chunk
    try:
        obs, infos = env_manager.reset({})
        env_num = len(obs["anchor"])
        env_dones = [False] * env_num
        for env_idx in range(active_env_num, env_num):
            env_dones[env_idx] = True
        task_states = []
        final_infos = [dict(info) for info in infos]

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
                    "task_type": plan["task_type"],
                    "visited_products": [],
                    "selected_options": [],
                    "visited_navigation": [],
                    "detail_evidence_text": [],
                    "search_history": [],
                    "query_attempt": 0,
                    "llm_calls": 0,
                    "recent_actions": [],
                    "recent_observations": [],
                    "step_count": 0,
                }
            )

        for _ in range(args.max_steps):
            actions = []
            decisions = []
            for env_idx in range(env_num):
                if env_dones[env_idx]:
                    actions.append("<think>done</think><action>click[back to search]</action>")
                    decisions.append({"decision_type": "done"})
                    continue
                decision = graph_agent.choose_action(
                    task_description=env_manager.tasks[env_idx],
                    observation=obs["anchor"][env_idx],
                    available_actions=infos[env_idx]["available_actions"],
                    plan_state=task_states[env_idx],
                )
                actions.append(f"<think>follow the HiSkill policy</think><action>{decision['action']}</action>")
                decisions.append(decision)

            next_obs, _rewards, dones, infos = env_manager.step(actions)
            for env_idx in range(env_num):
                if env_dones[env_idx]:
                    continue
                decision = decisions[env_idx]
                raw_action = decision["action"]
                lowered = raw_action.lower()
                state = task_states[env_idx]
                if _is_product_click(lowered):
                    product_id = lowered[6:-1]
                    state["visited_products"].append(product_id)
                    state["selected_options"] = []
                    state["visited_navigation"] = []
                    state["detail_evidence_text"] = []
                if lowered.startswith("search[") and lowered.endswith("]"):
                    state["search_history"].append(lowered[7:-1])
                    state["search_history"] = state["search_history"][-8:]
                    state["pending_search_rewrite"] = False
                    state["last_result_candidate_score"] = 0.0
                    state["last_result_candidate_title"] = ""
                    state["last_result_candidate_asin"] = ""
                    state["last_result_candidate_core_coverage"] = 0.0
                    state["last_result_candidate_option_values"] = {}
                    state["last_result_candidate_catalog_evidence"] = ""
                if lowered.startswith("click[") and lowered.endswith("]"):
                    target = lowered[6:-1]
                    if decision["decision_type"] == "graph_refine_search":
                        state["query_attempt"] += 1
                    if decision["decision_type"] == "graph_back_bad_product":
                        state["query_attempt"] += 1
                    if (
                        target == "back to search"
                        and state.get("visited_products")
                        and decision["decision_type"] not in {"graph_refine_search", "graph_back_bad_product"}
                    ):
                        state["query_attempt"] += 1
                    if target in {"description", "features", "reviews", "back to search", "< prev", "next >"}:
                        state["visited_navigation"].append(target)
                        if target in {"description", "features", "reviews"}:
                            state["detail_evidence_text"].append(next_obs["anchor"][env_idx])
                            state["detail_evidence_text"] = state["detail_evidence_text"][-6:]
                    else:
                        if target not in {"buy now"} and not _is_product_click(lowered):
                            state["selected_options"].append(_normalize_webshop_option(target))
                state["recent_actions"].append(raw_action)
                state["recent_actions"] = state["recent_actions"][-6:]
                state["recent_observations"].append(next_obs["anchor"][env_idx])
                state["recent_observations"] = state["recent_observations"][-6:]
                state["step_count"] += 1
                if dones[env_idx]:
                    final_infos[env_idx] = dict(infos[env_idx])
                    env_dones[env_idx] = True
                else:
                    final_infos[env_idx] = dict(infos[env_idx])
            obs = next_obs
            if all(env_dones):
                break

        episodes = []
        for env_idx in range(active_env_num):
            final_info = final_infos[env_idx]
            episodes.append(
                {
                    "won": bool(final_info.get("won", False)),
                    "task_score": float(final_info.get("task_score", 0.0)),
                }
            )
        return episodes
    finally:
        if owns_env_manager:
            env_manager.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--openai_key", default=os.environ.get("OPENAI_KEY", ""))
    parser.add_argument("--openai_api_base", default=os.environ.get("OPENAI_API_BASE", ""))
    parser.add_argument("--model_name", default=os.environ.get("GPT_MODEL", "gpt-3.5-turbo"))
    parser.add_argument("--graph_output_dir", default=str(OUTPUT_ROOT / "graphs" / "webshop_graph"))
    parser.add_argument("--env_num", type=int, default=2)
    parser.add_argument("--max_steps", type=int, default=15)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--top_k_skills", type=int, default=6)
    parser.add_argument("--num_cpus_per_env_worker", type=float, default=0.1)
    parser.add_argument("--disable_llm_abstraction", action="store_true")
    parser.add_argument("--max_llm_calls_per_episode", type=int, default=6)
    parser.add_argument("--use_full", action="store_true")
    parser.add_argument("--human_goals", action="store_true")
    parser.add_argument("--ray_local_mode", action="store_true")
    args = parser.parse_args()
    args.use_small = not args.use_full

    graph_output_dir = _resolve_run_path(args.graph_output_dir)

    artifact_path = graph_output_dir / "skill_graph_artifacts.json"
    if artifact_path.exists():
        graph_artifacts = load_json(str(artifact_path))
    else:
        memory_paths = [
            str(DATA_ROOT / "webshop" / "generated_memories_webshop.json"),
        ]
        graph_artifacts = build_webshop_skill_graph_artifacts(
            memory_paths=memory_paths,
            output_dir=str(graph_output_dir),
            api_key=args.openai_key,
            api_base=args.openai_api_base,
            model_name=args.model_name,
            use_llm_skill_abstraction=not args.disable_llm_abstraction,
        )
    graph = deserialize_graph(graph_artifacts["graph"])
    llm = _build_runtime_llm(args, "runtime_llm_cache.json")
    graph_agent = WebshopSkillGraphAgent(
        graph=graph,
        llm=llm,
        top_k_skills=args.top_k_skills,
        max_llm_calls_per_episode=args.max_llm_calls_per_episode,
        catalog_entries=_load_catalog_entries(args),
        use_graph_edges=True,
    )

    goal_indices = list(range(500))
    chunks = chunk_list(goal_indices, args.env_num)

    all_episodes = []
    config = build_env_config(args)
    config.data.train_batch_size = args.env_num
    env_manager = build_env_manager(args, config)
    try:
        for chunk in chunks:
            episodes = run_chunk(args, graph_agent, chunk, env_manager=env_manager)
            graph_agent.flush_cache()
            all_episodes.extend(episodes)
    finally:
        env_manager.close()

    summary = summarize_results(all_episodes)

    graph_agent.flush_cache()

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
