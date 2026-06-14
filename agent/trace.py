import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Any, Callable


@dataclass
class TraceEvent:
    step: str
    summary: str
    ts: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    tool: str | None = None
    prompt_hash: str | None = None   # content identity — used for grouping / lookup
    prompt_tag: str | None = None    # display label only (e.g. "route_v1")
    skill_version: str | None = None
    data: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        return {k: v for k, v in d.items() if v is not None}


# What: 6 事件轻量 trace（skill_loaded→route_decision→tool_call→tool_result→grounding_check→answer_generated）；每事件带 skill_version + prompt_hash
# Why: trace 要足够细让每步可审计；prompt_hash 是内容标识（而非 tag），保证不同版本的 trace 可以精确归因，不受人为版本命名影响
# Alternatives: 完整 OpenTelemetry（生产必要但 demo 过重）/ 不记 trace（黑盒）/ 记录 raw completion（暴露 prompt，有安全风险）
class Trace:
    def __init__(
        self,
        trace_id: str | None = None,
        on_emit: Callable[[dict], None] | None = None,
    ):
        self.trace_id: str = trace_id or str(uuid.uuid4())
        self.events: list[dict] = []
        self._on_emit = on_emit

    def emit(
        self,
        step: str,
        summary: str,
        tool: str | None = None,
        prompt_hash: str | None = None,
        prompt_tag: str | None = None,
        skill_version: str | None = None,
        data: dict | None = None,
    ) -> None:
        event = TraceEvent(
            step=step,
            summary=summary[:300],
            tool=tool,
            prompt_hash=prompt_hash,
            prompt_tag=prompt_tag,
            skill_version=skill_version,
            data=data or {},
        )
        event_dict = event.to_dict()
        event_dict["trace_id"] = self.trace_id
        event_dict["seq"] = len(self.events)
        self.events.append(event_dict)
        if self._on_emit is not None:
            self._on_emit(event_dict)
