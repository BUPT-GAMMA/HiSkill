import json
from pathlib import Path


def save_json(payload, path: str):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)


def load_json(path: str):
    with open(path, "r") as file:
        return json.load(file)
