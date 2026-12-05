"""SQLite logging for 'Report Inaccurate Translation' (Section 4.3 / C3)."""
import sqlite3
from datetime import datetime, timezone

DB_PATH = "feedback.db"
FIELDS = ("id", "timestamp", "source_text", "source_lang", "target_lang", "output_text", "comment")


def _conn(path=DB_PATH):
    con = sqlite3.connect(path)
    con.execute("""CREATE TABLE IF NOT EXISTS feedback (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT NOT NULL,
        source_text TEXT NOT NULL,
        source_lang TEXT NOT NULL,
        target_lang TEXT NOT NULL,
        output_text TEXT NOT NULL,
        comment TEXT DEFAULT '')""")
    return con


def add_report(source_text, source_lang, target_lang, output_text, comment="", path=DB_PATH):
    ts = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with _conn(path) as con:  # no user names, IPs or other personal data are stored
        cur = con.execute("INSERT INTO feedback (timestamp, source_text, source_lang, target_lang, output_text, comment)"
                          " VALUES (?,?,?,?,?,?)", (ts, source_text, source_lang, target_lang, output_text, comment))
        return cur.lastrowid


def list_reports(limit=50, path=DB_PATH):
    with _conn(path) as con:
        rows = con.execute(f"SELECT {','.join(FIELDS)} FROM feedback ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        n = con.execute("SELECT COUNT(*) FROM feedback").fetchone()[0]
    return n, [dict(zip(FIELDS, r)) for r in rows]
