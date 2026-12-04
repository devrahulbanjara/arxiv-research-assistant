"""Offline test setup: no Qdrant, no Gemini, no model downloads.

`src.core.config` builds `Settings()` at import time and requires a few env
vars, so dummy values are set before any `src` module is imported.
"""

import os

os.environ.setdefault("QDRANT_URL", "http://localhost:6333")
os.environ.setdefault("POSTGRES_DATABASE_URL", "postgresql+psycopg2://u:p@localhost/db")
os.environ.setdefault("GEMINI_API_KEY", "test-key")
os.environ.setdefault("GEMINI_MODEL", "test-model")
