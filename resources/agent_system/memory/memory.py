from typing import Any, Dict, List, Tuple


class SimpleMemory:
    def __init__(self):
        self._data = None
        self.keys = None
        self.batch_size = 0

    def __len__(self):
        return len(self._data)

    def __getitem__(self, idx):
        return self._data[idx]

    def reset(self, batch_size: int):
        if self._data is not None:
            self._data.clear()
        self._data = [[] for _ in range(batch_size)]
        self.batch_size = batch_size
        self.keys = None

    def store(self, record: Dict[str, List[Any]]):
        if self.keys is None:
            self.keys = list(record.keys())
        assert self.keys == list(record.keys())

        for env_idx in range(self.batch_size):
            self._data[env_idx].append({key: record[key][env_idx] for key in self.keys})

    def fetch(
        self,
        history_length: int,
        obs_key: str = "text_obs",
        action_key: str = "action",
    ) -> Tuple[List[str], List[int]]:
        memory_contexts, valid_lengths = [], []
        for env_idx in range(self.batch_size):
            recent = self._data[env_idx][-history_length:]
            valid_len = len(recent)
            start_idx = len(self._data[env_idx]) - valid_len
            lines = []
            for offset, record in enumerate(recent):
                step_num = start_idx + offset + 1
                lines.append(
                    f"[Observation {step_num}: '{record[obs_key]}', Action {step_num}: '{record[action_key]}']"
                )
            memory_contexts.append("\n".join(lines))
            valid_lengths.append(valid_len)
        return memory_contexts, valid_lengths
