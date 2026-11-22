import sqlite3
from pathlib import Path
from .settings import STATE_DB

def connect():
    STATE_DB.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(STATE_DB)
    db.execute("""
        CREATE TABLE IF NOT EXISTS videos (
            video_id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            channel_id TEXT NOT NULL,
            channel_name TEXT NOT NULL,
            url TEXT NOT NULL,
            processed_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
    """)
    # Records every video the worker has attempted, including videos that
    # produced no clips or failed. This prevents repeat downloads/analysis on
    # every restart. Existing successful rows in `videos` remain compatible.
    db.execute("""
        CREATE TABLE IF NOT EXISTS video_attempts (
            video_id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            channel_id TEXT NOT NULL,
            channel_name TEXT NOT NULL,
            url TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'processing',
            detail TEXT,
            attempted_at TEXT DEFAULT CURRENT_TIMESTAMP,
            updated_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
    """)
    db.execute("""
        CREATE TABLE IF NOT EXISTS clips (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            video_id TEXT NOT NULL,
            start_seconds REAL NOT NULL,
            end_seconds REAL NOT NULL,
            category TEXT NOT NULL,
            score REAL NOT NULL,
            path TEXT NOT NULL,
            metadata_path TEXT NOT NULL,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
    """)
    db.commit()
    return db

def seen_video(video_id):
    db = connect()
    row = db.execute(
        "SELECT 1 FROM videos WHERE video_id=? UNION ALL "
        "SELECT 1 FROM video_attempts WHERE video_id=? LIMIT 1",
        (video_id, video_id)
    ).fetchone()
    db.close()
    return row is not None


def begin_attempt(video):
    """Reserve a video unless it has already been successfully processed."""
    db = connect()

    already_done = db.execute(
        "SELECT 1 FROM videos WHERE video_id=?", (video["id"],)
    ).fetchone()

    if already_done:
        db.close()
        return False

    db.execute(
        """INSERT INTO video_attempts
           (video_id,title,channel_id,channel_name,url,status,detail)
           VALUES(?,?,?,?,?,'processing',NULL)
           ON CONFLICT(video_id) DO UPDATE SET
               title=excluded.title,
               channel_id=excluded.channel_id,
               channel_name=excluded.channel_name,
               url=excluded.url,
               status='processing',
               detail=NULL,
               updated_at=CURRENT_TIMESTAMP""",
        (video["id"], video["title"], video["channel_id"],
         video["channel_name"], video["url"])
    )

    db.commit()
    db.close()
    return True

def update_attempt(video_id, status, detail=None):
    db = connect()
    db.execute(
        """UPDATE video_attempts
           SET status=?, detail=?, updated_at=CURRENT_TIMESTAMP
           WHERE video_id=?""",
        (status, detail, video_id)
    )
    db.commit()
    db.close()

def mark_video(video):
    db = connect()
    db.execute(
        """INSERT OR IGNORE INTO videos(video_id,title,channel_id,channel_name,url)
           VALUES(?,?,?,?,?)""",
        (
            video["id"], video["title"], video["channel_id"],
            video["channel_name"], video["url"]
        )
    )
    db.execute(
        """UPDATE video_attempts SET status='completed', detail=NULL,
           updated_at=CURRENT_TIMESTAMP WHERE video_id=?""",
        (video["id"],)
    )
    db.commit()
    db.close()

def add_clip(video_id, start, end, category, score, path, metadata_path):
    db = connect()
    db.execute(
        """INSERT INTO clips(video_id,start_seconds,end_seconds,category,score,path,metadata_path)
           VALUES(?,?,?,?,?,?,?)""",
        (video_id, start, end, category, score, path, metadata_path)
    )
    db.commit()
    db.close()
