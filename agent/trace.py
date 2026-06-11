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
    prompt_version: str | None = None
    skill_version: str | None = None
    data: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        return {k: v for k, v in d.items() if v is not None}


# What: 6 事件轻量 trace（skill_loaded→route_decision→tool_call→tool_result→grounding_check→answer_generated）；每事件带 skill_version + prompt_version
# Why: trace 要足够细让每步可审计，但不记 raw LLM completion / 完整 prompt（安全风险 + 无审计增量价值）；version 字段支持 A/B 测试和问题回溯
# Alternatives: 完整 OpenTelemetry 接入（生产必要但 demo 过重）/ 不记 trace 直接看输出（黑盒，无法定位哪步出错）/ 记录 raw completion（暴露 system prompt，有安全风险）
class Trace:
    def __init__(
        self,
        trace_id: str | None = None,
        on_emit: Callable[[dict], None] | None = None,
    ):
        # trace_id threads through logs, WebSocket frames, and DB rows so one
        # request is end-to-end traceable. Generate a UUID if not supplied.
        self.trace_id: str = trace_id or str(uuid.uuid4())
        self.events: list[dict] = []
        # Optional callback fired after each emit — used by the WebSocket layer
        # (Layer 2) to stream events in real time without coupling trace to
        # transport. Must be non-blocking; async callers use call_soon_threadsafe.
        self._on_emit = on_emit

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
        event_dict = event.to_dict()
        # Inject cross-cutting fields so every event carries the same trace_id
        # and a monotonically increasing sequence number for ordering.
        event_dict["trace_id"] = self.trace_id
        event_dict["seq"] = len(self.events)
        self.events.append(event_dict)
        if self._on_emit is not None:
            self._on_emit(event_dict)
