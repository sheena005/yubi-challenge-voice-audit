"""Read JSONL events and group them into calls."""
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from .models import Event


@dataclass
class Loaded:
    calls: dict[str, list[Event]]
    rejected: list[str]


def load_jsonl(path: str | Path) -> Loaded:
    """Bad lines are reported, never guessed at. A call missing them shows up as INCOMPLETE."""
    calls: dict[str, list[Event]] = defaultdict(list)
    rejected = []
    with open(path, "rb") as fh:
        for number, raw in enumerate(fh, 1):
            try:
                line = raw.decode("utf-8-sig")      # Windows tools often write a BOM
                if not line.strip() or line.startswith("#"):
                    continue
                event = Event.model_validate(json.loads(line))
            except (ValueError, RecursionError) as exc:     # bad bytes, bad JSON, bad event
                rejected.append(f"line {number}: {str(exc).splitlines()[0]}")
                continue
            calls[event.call_id].append(event)
    return Loaded(dict(calls), rejected)
