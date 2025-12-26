from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, List


def save_feature_order(path: Path, names: Iterable[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"features": list(names)}
    with path.open("w") as f:
        json.dump(payload, f, indent=2)


def load_feature_order(path: Path) -> List[str]:
    with path.open() as f:
        payload = json.load(f)
    return list(payload["features"])
