from pathlib import Path
import os
import yaml

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DOWNLOADS = DATA / "downloads"
CLIPS = DATA / "clips"
STATE_DB = DATA / "state.sqlite3"

DOWNLOADS.mkdir(parents=True, exist_ok=True)
CLIPS.mkdir(parents=True, exist_ok=True)

with open(ROOT / "config.yaml", "r", encoding="utf-8") as f:
    CFG = yaml.safe_load(f)

YOUTUBE_API_KEY = os.environ.get("YOUTUBE_API_KEY", "")
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", CFG.get("detector", {}).get("gemini_model", "gemini-2.5-flash"))

POLL_MINUTES = int(os.environ.get(
    "POLL_MINUTES",
    CFG.get("worker", {}).get("poll_minutes", 30)
))
YOUTUBE_COOKIES_FILE = os.environ.get("YOUTUBE_COOKIES_FILE", "")
