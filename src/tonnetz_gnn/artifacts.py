"""Write complete JSON artifacts without replacing existing files."""

import json
from pathlib import Path


def save_json(content: dict, path: Path) -> None:
    serialized = json.dumps(content, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as destination:
        destination.write(serialized)
