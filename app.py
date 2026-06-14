from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from agent.runner import run

app = FastAPI(title="AI Growth Copilot")

WEB_DIR = Path(__file__).parent / "web"
app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


class RunRequest(BaseModel):
    lead_text: str


@app.get("/")
def index():
    return FileResponse(str(WEB_DIR / "index.html"))


@app.post("/api/run")
async def run_analysis(req: RunRequest):
    if not req.lead_text.strip():
        raise HTTPException(status_code=400, detail="lead_text cannot be empty")
    try:
        result = await run(req.lead_text.strip())
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    return JSONResponse(content=result)


@app.get("/health")
def health():
    return {"status": "ok"}
