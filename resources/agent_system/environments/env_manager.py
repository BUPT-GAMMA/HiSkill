from typing import List

from .base import EnvironmentManagerBase, to_numpy
from .prompts import ALFWORLD_TEMPLATE, ALFWORLD_TEMPLATE_NO_HIS
from ..memory import SimpleMemory


def parse_gamefile(infos):
    gamefiles = []
    for info in infos:
        gamefiles.append(info.get("extra.gamefile"))
    return gamefiles


def set_gamefile(infos, gamefiles):
    for index, info in enumerate(infos):
        info["extra.gamefile"] = gamefiles[index] if index < len(gamefiles) else None
    return infos


class AlfWorldEnvironmentManager(EnvironmentManagerBase):
    def __init__(self, envs, projection_f, config):
        self.memory = SimpleMemory()
        super().__init__(envs, projection_f, config)

    def reset(self, kwargs):
        del kwargs
        text_obs, image_obs, infos = self.envs.reset()
        self.gamefile = parse_gamefile(infos)
        self.memory.reset(batch_size=len(text_obs))
        self.tasks = []
        self.pre_text_obs = text_obs
        self.extract_task(text_obs)

        full_text_obs = self.build_text_obs(text_obs, self.envs.get_admissible_commands, init=True)
        return {"text": full_text_obs, "image": image_obs, "anchor": text_obs}, infos

    def step(self, text_actions: List[str]):
        actions, valids = self.projection_f(text_actions, self.envs.get_admissible_commands)
        text_obs, image_obs, rewards, dones, infos = self.envs.step(actions)
        self.memory.store({"text_obs": self.pre_text_obs, "action": actions})
        self.pre_text_obs = text_obs

        full_text_obs = self.build_text_obs(text_obs, self.envs.get_admissible_commands)
        if infos and infos[0].get("extra.gamefile") is None:
            infos = set_gamefile(infos, self.gamefile)

        for index, info in enumerate(infos):
            info["is_action_valid"] = to_numpy(valids[index])

        return (
            {"text": full_text_obs, "image": image_obs, "anchor": text_obs},
            to_numpy(rewards),
            to_numpy(dones),
            infos,
        )

    def extract_task(self, text_obs: List[str]):
        for obs in text_obs:
            task_start = obs.find("Your task is to: ")
            if task_start == -1:
                raise ValueError("Task description not found in text observation.")
            self.tasks.append(obs[task_start + len("Your task is to: "):].strip())

    def build_text_obs(self, text_obs: List[str], admissible_actions: List[List[str]], init: bool = False) -> List[str]:
        if not init and self.config.env.history_length > 0:
            memory_contexts, valid_lens = self.memory.fetch(
                self.config.env.history_length,
                obs_key="text_obs",
                action_key="action",
            )
        else:
            memory_contexts = [""] * len(text_obs)
            valid_lens = [0] * len(text_obs)

        postprocess_text_obs = []
        for index, observation in enumerate(text_obs):
            action_text = "\n ".join(f"'{action}'" for action in admissible_actions[index] if action != "help")
            if init or self.config.env.history_length <= 0:
                obs = ALFWORLD_TEMPLATE_NO_HIS.format(
                    current_observation=observation,
                    admissible_actions=action_text,
                )
            else:
                obs = ALFWORLD_TEMPLATE.format(
                    task_description=self.tasks[index],
                    step_count=len(self.memory[index]),
                    history_length=valid_lens[index],
                    action_history=memory_contexts[index],
                    current_step=len(self.memory[index]) + 1,
                    current_observation=observation,
                    admissible_actions=action_text,
                )
            postprocess_text_obs.append(obs)
        return postprocess_text_obs
