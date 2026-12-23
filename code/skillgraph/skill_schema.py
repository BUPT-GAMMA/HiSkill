from dataclasses import asdict, dataclass, field
from typing import Dict, List


@dataclass
class Skill:
    skill_id: str
    env_name: str
    task_type: str
    name: str
    description: str
    core_ops: List[str]
    task_subtype: str = ""
    title: str = ""
    principle: str = ""
    when_to_apply: str = ""
    page_stage: str = "mixed"
    constraint_tags: List[str] = field(default_factory=list)
    prestates: List[str] = field(default_factory=list)
    poststates: List[str] = field(default_factory=list)
    query_examples: List[str] = field(default_factory=list)
    action_examples: List[str] = field(default_factory=list)
    support_ops: List[str] = field(default_factory=list)
    recovery_ops: List[str] = field(default_factory=list)
    failure_modes: List[str] = field(default_factory=list)
    examples: List[str] = field(default_factory=list)
    support: int = 0
    skill_kind: str = "compositional"
    action_signature: List[str] = field(default_factory=list)
    arg_candidates: Dict[str, List[str]] = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)
