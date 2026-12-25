"""Send scheduled aggregate summary after configuring private bridge."""

from dotenv import load_dotenv
from src.utils.paths import ROOT
from app.store import connection
from app.workflow import aggregate_report

if __name__ == "__main__":
    load_dotenv(ROOT / ".env")
    with connection() as c:
        print(aggregate_report(c))
