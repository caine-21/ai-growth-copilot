from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Any


@dataclass
class TraceEvent:
    step: str
    summary: str
    ts: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    tool: str | None = None
    prompt_version: str | None = None
    skill_version: str | None = None
    data: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        return {k: v for k, v in d.items() if v is not None}


class Trace:
    def __init__(self):
        self.events: list[dict] = []

    def emit(
        self,
        step: str,
        summary: str,
        tool: str | None = None,
        prompt_version: str | None = None,
        skill_version: str | None = None,
        data: dict | None = None,
    ) -> None:
        event = TraceEvent(
            step=step,
            summary=summary[:300],  # cap — never expose full CoT
            tool=tool,
            prompt_version=prompt_version,
            skill_version=skill_version,
            data=data or {},
        )
        self.events.append(event.to_dict())
