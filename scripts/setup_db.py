"""Initialize owner-specific SQLite and accounts."""

from dotenv import load_dotenv

from app.store import init
from src.utils.paths import ROOT

if __name__ == "__main__":
    load_dotenv(ROOT / ".env")
    init()
    print("Database initialized")
