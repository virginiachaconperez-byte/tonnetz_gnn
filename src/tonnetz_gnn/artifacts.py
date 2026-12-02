"""Write complete artifacts without replacing existing files."""

import json
from pathlib import Path


def save_text(text: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as destination:
        destination.write(text)


def save_json(content: dict, path: Path) -> None:
    save_text(json.dumps(content, indent=2, allow_nan=False) + "\n", path)
