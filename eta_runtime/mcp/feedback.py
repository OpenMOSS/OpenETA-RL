"""Persist agent tool feedback from the submit tool."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path


def record_tool_feedback(
    episode_id: str,
    feedback: list[str] | None,
    *,
    root: Path | None = None,
) -> Path | None:
    """Merge feedback into ``.eta-feedback/<episode>.json``.

    submit records feedback before calling the backend, so it is written even
    when the benchmark has already ended and submit itself fails.
    """
    if not feedback:
        return None
    cleaned = list(dict.fromkeys(item.strip() for item in feedback if item.strip()))
    if not cleaned:
        return None

    directory = Path(root) if root is not None else Path.cwd() / ".eta-feedback"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{Path(episode_id).name}.json"

    existing: list[str] = []
    if path.exists():
        try:
            previous = json.loads(path.read_text())
            if isinstance(previous.get("tool_feedback"), list):
                existing = [str(item) for item in previous["tool_feedback"]]
        except (OSError, json.JSONDecodeError, AttributeError):
            existing = []

    merged = list(dict.fromkeys([*existing, *cleaned]))
    payload = {
        "episode_id": episode_id,
        "tool_feedback": merged,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(path)
    return path
