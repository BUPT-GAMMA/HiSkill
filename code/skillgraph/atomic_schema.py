from dataclasses import asdict, dataclass, field
from typing import Dict, List


@dataclass
class AtomicOp:
    op_id: str
    env_name: str
    action_type: str
    args: Dict[str, str]
    raw_action: str
    normalized_action: str
    placeholders: Dict[str, str] = field(default_factory=dict)
    support: int = 0

    def to_dict(self):
        return asdict(self)


@dataclass
class TrajectoryRecord:
    task_id: str
    env_name: str
    task_description: str
    task_type: str
    steps: List[Dict]
    success: bool
    metadata: Dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)
