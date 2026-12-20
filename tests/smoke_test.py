"""Isolated SQLite smoke test; does not touch the user's real data/papers.db."""
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import backend.storage as storage

with tempfile.TemporaryDirectory(prefix="paper_analyser_test_") as tmp:
    storage.DB_PATH = Path(tmp) / "smoke.db"
    storage.UPLOAD_DIR = Path(tmp) / "uploads"
    storage.EXTRACTED_DIR = Path(tmp) / "extracted"
    storage.UPLOAD_DIR.mkdir()
    storage.EXTRACTED_DIR.mkdir()

    storage.initialize_database()
    paper_id = storage.reserve_paper("smoke-paper.pdf")
    run_id = storage.create_analysis_run(paper_id)
    storage.update_analysis_run(run_id, "RUNNING", "SMOKE_TEST", "Testing run persistence")
    assert storage.get_analysis_run(run_id)["status"] == "RUNNING"
    pdf_path = storage.UPLOAD_DIR / f"paper_{paper_id}.pdf"
    pdf_path.write_bytes(b"%PDF-test-placeholder")
    storage.complete_paper(
        paper_id,
        {"title": "Smoke Test Research Paper", "author": "Test Author", "page_count": 2},
        "# Test report",
        pdf_path,
        {"figures": []},
    )
    saved = storage.save_chunks(
        paper_id,
        ["[PAGE 1] Transformer attention is used in this example.", "[PAGE 2] The experiment reports a result."],
        ["Chunk one note", "Chunk two note"],
    )
    assert len(saved) == 2
    assert storage.get_chunks(paper_id)[0]["llm_note"] == "Chunk one note"
    assert storage.search_keyword("transformer attention", 5)
    assert all(row["paper_id"] == paper_id for row in storage.search_keyword("transformer attention", 5, paper_ids=[paper_id]))

    session_id = storage.create_session("Smoke test")
    storage.add_message(session_id, "user", "What is attention?")
    storage.add_message(session_id, "assistant", "It is a mechanism.", [{"id": saved[0]["chunk_id"], "score": 0.5}])
    messages = storage.get_messages(session_id)
    assert len(messages) == 2
    assert messages[1]["sources"][0]["chunk_id"] == saved[0]["chunk_id"]

    assert storage.get_paper(paper_id)["title"] == "Smoke Test Research Paper"
    assert storage.delete_paper(paper_id) is True
    assert storage.get_paper(paper_id) is None
    storage.update_analysis_run(run_id, "COMPLETED", "COMPLETED", "Smoke test finished", completed=True)
    assert storage.get_analysis_run(run_id)["status"] == "COMPLETED"
    assert not pdf_path.exists()

print("PASS: SQLite schema, paper lifecycle, chunk notes, FTS5, chat history, citations, analysis-run status and file deletion.")
