# Layer 3 Phase A: app/db/raw.py      — bare asyncpg pool + SQL
# Layer 3 Phase B: app/db/session.py  — SQLAlchemy 2.0 async engine
#                  app/db/models.py   — AnalysisRun + AnalysisEvent ORM
#                  app/db/deps.py     — get_session FastAPI dependency
