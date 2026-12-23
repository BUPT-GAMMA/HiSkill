from typing import List, Tuple

import numpy as np
import torch


def to_numpy(data):
    if isinstance(data, torch.Tensor):
        return data.detach().cpu().numpy()
    if isinstance(data, np.ndarray):
        return data
    if isinstance(data, (int, float, bool, Tuple, List)):
        return np.array(data)
    raise ValueError(f"Unsupported type: {type(data)})")


class EnvironmentManagerBase:
    def __init__(self, envs, projection_f, config):
        self.envs = envs
        self.projection_f = projection_f
        self.config = config

    def close(self) -> None:
        self.envs.close()
