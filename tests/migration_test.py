"""Check migration from the V4.1 text-primary-key papers table."""
import sys
import tempfile
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import backend.storage as storage

with tempfile.TemporaryDirectory(prefix="paper_analyser_migration_") as tmp:
    storage.DB_PATH = Path(tmp) / "legacy.db"
    storage.UPLOAD_DIR = Path(tmp) / "uploads"
    storage.EXTRACTED_DIR = Path(tmp) / "extracted"
    storage.UPLOAD_DIR.mkdir()
    storage.EXTRACTED_DIR.mkdir()
    with sqlite3.connect(storage.DB_PATH) as c:
        c.execute("""CREATE TABLE papers (
            id TEXT PRIMARY KEY, filename TEXT NOT NULL, title TEXT NOT NULL,
            author TEXT NOT NULL DEFAULT '', page_count INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL, report_json TEXT NOT NULL DEFAULT '',
            metadata_json TEXT NOT NULL DEFAULT '{}', assets_json TEXT NOT NULL DEFAULT '{}',
            file_path TEXT NOT NULL DEFAULT '')""")
        c.execute("INSERT INTO papers VALUES(?,?,?,?,?,?,?,?,?,?)", (
            "legacy-text-id", "legacy.pdf", "Legacy paper title", "Author", 4,
            "2026-01-01T00:00:00+00:00", "# Legacy report", "{}", "{}", ""
        ))
    storage.initialize_database()
    papers = storage.list_papers()
    assert len(papers) == 1
    assert isinstance(papers[0]["id"], int)
    assert papers[0]["title"] == "Legacy paper title"
print("PASS: V4.1 text-ID paper table migrated to V5 integer IDs.")
