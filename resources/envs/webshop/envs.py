import os
import warnings
from pathlib import Path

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

import ray
try:
    import gym
except ImportError:  
    import gymnasium as gym
import numpy as np


def _webshop_root():
    root = Path(os.environ.get("WEBSHOP_ROOT", "")).expanduser()
    if not str(root):
        root = Path(__file__).resolve().parents[1] / "WebShop"
    if not root.exists():
        raise FileNotFoundError("WebShop repository not found. Clone it to resources/envs/WebShop or set WEBSHOP_ROOT.")
    return str(root)




class WebshopWorker:
    
    def __init__(self, seed, env_kwargs):
        
        import sys
        project_root = _webshop_root()
        if project_root not in sys.path:
            sys.path.insert(0, project_root)
        from web_agent_site.envs import WebAgentTextEnv  
        
        env_kwargs['seed'] = seed
        self.env = gym.make('WebAgentTextEnv-v0', **env_kwargs)
    
    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        info = dict(info or {})  
        info['available_actions'] = self.env.get_available_actions()
        info['task_score'] = reward

        
        if done and reward == 1.0:
            info['won'] = True
            reward = 10.0
        else:
            info['won'] = False
            reward = 0

        return obs, reward, done, info
    
    def reset(self, idx):
        obs, info = self.env.reset(session=idx)
        info = dict(info or {})
        info['available_actions'] = self.env.get_available_actions()
        info['won'] = False
        return obs, info
    
    def render(self, mode_for_render):
        rendered = self.env.render(mode=mode_for_render)
        return rendered
    
    def get_available_actions(self):
        return self.env.get_available_actions()
    
    def get_goals(self):
        return self.env.server.goals
    
    def close(self):
        self.env.close()


class LocalWebshopWorker:

    def __init__(self, seed, env_kwargs, shared_server=None):
        import sys
        project_root = _webshop_root()
        if project_root not in sys.path:
            sys.path.insert(0, project_root)
        from web_agent_site.envs import WebAgentTextEnv  

        env_kwargs = dict(env_kwargs)
        env_kwargs['seed'] = seed
        if shared_server is not None:
            env_kwargs['server'] = shared_server
        self.env = gym.make('WebAgentTextEnv-v0', **env_kwargs)

    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        info = dict(info or {})
        info['available_actions'] = self.env.get_available_actions()
        info['task_score'] = reward
        if done and reward == 1.0:
            info['won'] = True
            reward = 10.0
        else:
            info['won'] = False
            reward = 0
        return obs, reward, done, info

    def reset(self, idx):
        obs, info = self.env.reset(session=idx)
        info = dict(info or {})
        info['available_actions'] = self.env.get_available_actions()
        info['won'] = False
        return obs, info

    def render(self, mode_for_render):
        return self.env.render(mode=mode_for_render)

    def get_available_actions(self):
        return self.env.get_available_actions()

    def get_goals(self):
        return self.env.server.goals

    def close(self):
        self.env.close()






class WebshopMultiProcessEnv(gym.Env):
    def __init__(
        self,
        seed: int,
        env_num: int,
        group_n: int,
        resources_per_worker: dict,
        is_train: bool = True,
        env_kwargs: dict = None,
    ) -> None:
        super().__init__()
        self.use_local_workers = (env_kwargs or {}).get("use_local_workers", False)

        
        if not self.use_local_workers and not ray.is_initialized():
            ray.init(
                ignore_reinit_error=True,
                include_dashboard=False,
                logging_level=40,
                local_mode=(env_kwargs or {}).get("ray_local_mode", False),
            )

        self.group_n = group_n
        self.env_num = env_num
        self.num_processes = env_num * group_n
        self.is_train = is_train
        if not is_train: assert group_n == 1

        self._rng = np.random.RandomState(seed)

        self._env_kwargs = env_kwargs if env_kwargs is not None else {'observation_mode': 'text', 'num_products': None}
        self._assigned_goal_idxs = (env_kwargs or {}).get('assigned_goal_idxs_per_worker')
        if self._assigned_goal_idxs is not None:
            assert len(self._assigned_goal_idxs) == self.num_processes, 'assigned_goal_idxs_per_worker must match num_processes'

        
        env_worker = None if self.use_local_workers else ray.remote(**resources_per_worker)(WebshopWorker)
        self._workers = []
        shared_server = None
        share_local_server = self.use_local_workers and self._env_kwargs.get("share_local_server", False)
        for i in range(self.num_processes):
            if self.use_local_workers:
                worker = LocalWebshopWorker(seed + (i // self.group_n), self._env_kwargs, shared_server=shared_server)
                if share_local_server and shared_server is None:
                    shared_server = worker.env.server
            else:
                worker = env_worker.remote(seed + (i // self.group_n), self._env_kwargs)
            self._workers.append(worker)

        
        if self.use_local_workers:
            goals = self._workers[0].get_goals()
        else:
            goals_future = self._workers[0].get_goals.remote()
            goals = ray.get(goals_future)

        
        
        
        
        
        
        
        
        
        

        if not self.is_train:
            self.goal_idxs = range(500)
        else:
            self.goal_idxs = range(500, len(goals))
            
        print(self.goal_idxs)

    
    
    

    def step(self, actions: list[str]):
        if len(actions) != self.num_processes:
            raise ValueError(
                f'Expected {self.num_processes} actions, got {len(actions)}',
            )

        
        futures = []
        for worker, action in zip(self._workers, actions):
            if self.use_local_workers:
                futures.append(worker.step(action))
            else:
                future = worker.step.remote(action)
                futures.append(future)

        
        results = futures if self.use_local_workers else ray.get(futures)
        obs_list, reward_list, done_list, info_list = [], [], [], []
        for obs, reward, done, info in results:
            obs_list.append(obs)
            reward_list.append(reward)
            done_list.append(done)
            info_list.append(info)

        return obs_list, reward_list, done_list, info_list

    def reset(self):
        if self._assigned_goal_idxs is not None:
            idx = list(self._assigned_goal_idxs)
        else:
            idx = self._rng.choice(self.goal_idxs, size=self.env_num, replace=False)
            idx = np.repeat(idx, self.group_n).tolist()

        
        futures = []
        for worker, i in zip(self._workers, idx):
            if self.use_local_workers:
                futures.append(worker.reset(i))
            else:
                future = worker.reset.remote(i)
                futures.append(future)

        
        results = futures if self.use_local_workers else ray.get(futures)
        obs_list, info_list = [], []
        for obs, info in results:
            obs_list.append(obs)
            info_list.append(info)

        return obs_list, info_list

    def set_assigned_goal_idxs(self, goal_idxs: list[int] | None):
        if goal_idxs is None:
            self._assigned_goal_idxs = None
            return
        if len(goal_idxs) != self.num_processes:
            raise ValueError(
                f'assigned_goal_idxs_per_worker must match num_processes={self.num_processes}, got {len(goal_idxs)}',
            )
        self._assigned_goal_idxs = list(goal_idxs)

    
    
    

    def render(self, mode: str = 'text', env_idx: int = None):
        if env_idx is not None:
            if self.use_local_workers:
                return self._workers[env_idx].render(mode)
            future = self._workers[env_idx].render.remote(mode)
            return ray.get(future)

        futures = []
        for worker in self._workers:
            if self.use_local_workers:
                futures.append(worker.render(mode))
            else:
                future = worker.render.remote(mode)
                futures.append(future)
        
        return futures if self.use_local_workers else ray.get(futures)

    
    
    

    def close(self):
        if getattr(self, '_closed', False):
            return

        
        close_futures = []
        for worker in getattr(self, '_workers', []):
            if self.use_local_workers:
                worker.close()
            else:
                future = worker.close.remote()
                close_futures.append(future)
        
        
        if close_futures:
            ray.get(close_futures)
        
        
        if not self.use_local_workers:
            for worker in getattr(self, '_workers', []):
                ray.kill(worker)
            
        self._closed = True

    def __del__(self):  
        self.close()






def build_webshop_envs(
    seed: int,
    env_num: int,
    group_n: int,
    resources_per_worker: dict,
    is_train: bool = True,
    env_kwargs: dict = None,
):
    return WebshopMultiProcessEnv(
        seed=seed,
        env_num=env_num,
        group_n=group_n,
        resources_per_worker=resources_per_worker,
        is_train=is_train,
        env_kwargs=env_kwargs,
    )
