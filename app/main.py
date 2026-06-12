"""FastAPI application — entry point and route mounting.

Layer 1 of the production upgrade:
  - app/ package scaffold
  - app/core/config.py  (pydantic-settings BaseSettings)
  - trace_id threading through Trace → runner → response

Startup:
    uvicorn app:app --reload          (old command still works via app/__init__.py)
    uvicorn app.main:app --reload     (explicit form)
"""

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, WebSocket
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from agent.runner import run
from app.api.ws import handle as ws_handle
from app.core.config import settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Layer 3: create tables on startup if DATABASE_URL is configured.
    # CREATE TABLE IF NOT EXISTS — idempotent, safe to run every time.
    if settings.database_url:
        try:
            from app.db.raw import create_tables
            await create_tables()
            print("[db] tables ready")
        except Exception as exc:
            # Non-fatal: app still runs, persistence just won't work.
            print(f"[db] startup failed: {exc} — running without persistence")
    yield
    if settings.database_url:
        from app.db.raw import close_pool
        await close_pool()


app = FastAPI(title="AI Growth Copilot", lifespan=lifespan)

WEB_DIR = Path(__file__).parent.parent / "web"
app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


# ── Layer 2: WebSocket Trace Dashboard ───────────────────────────────────────
@app.websocket("/ws/run")
async def websocket_run(websocket: WebSocket):
    """Real-time Agent trace streaming endpoint.

    Each ReAct step (skill_loaded → route_decision → tool_call → tool_result
    → grounding_check → answer_generated) is pushed to the client as it
    happens. See app/api/ws.py for the full wire protocol.
    """
    await ws_handle(websocket)


class RunRequest(BaseModel):
    lead_text: str


@app.get("/")
def index():
    return FileResponse(str(WEB_DIR / "index.html"))


@app.post("/api/run")
def run_analysis(req: RunRequest):
    if not req.lead_text.strip():
        raise HTTPException(status_code=400, detail="lead_text cannot be empty")
    try:
        result = run(req.lead_text.strip())
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    return JSONResponse(content=result)


@app.get("/health")
def health():
    return {"status": "ok"}
