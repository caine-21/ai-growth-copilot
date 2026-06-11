# Re-export FastAPI app so `uvicorn app:app --reload` still works after the
# project was restructured from a single app.py into the app/ package.
from app.main import app  # noqa: F401
