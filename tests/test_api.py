"""Automated tests for chunker, extractor, store security, and FastAPI endpoints."""

import os
import tempfile
import pymupdf
import pytest
from fastapi.testclient import TestClient

os.environ["FAKE_MODELS"] = "1"

from app import chunker, config as C, extract, store
from app.main import app

client = TestClient(app)


def _make_sample_pdf(path: str, two_column: bool = True) -> None:
    doc = pymupdf.open()
    page = doc.new_page(width=600, height=800)
    if two_column:
        # Left column
        page.insert_text((50, 60), "11.1 Production of Sound")
        page.insert_text((50, 90), "Sound is produced by vibrating objects. When a school bell is struck by a hammer, it vibrates and produces sound waves.")
        page.insert_text((50, 150), "A stretched rubber band vibrates back and forth when plucked. In humans, vocal cords vibrate to produce voice.")
        # Right column
        page.insert_text((320, 60), "11.2 Propagation of Sound")
        page.insert_text((320, 90), "Sound travels through a medium as longitudinal waves of compression and rarefaction created by a vibrating tuning fork.")
        page.insert_text((320, 150), "The speed of sound in air at 0 degrees Celsius is 331 m/s. Sound reflects off hard surfaces causing an echo.")
    else:
        page.insert_text((50, 60), "Short text.")
    doc.save(path)
    doc.close()


def test_store_blocks_path_traversal():
    with pytest.raises(ValueError):
        store.tdir("../../etc")
    with pytest.raises(ValueError):
        store.tdir("abc-123")


def test_extract_two_column_and_scanned():
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        path = tmp.name
    try:
        _make_sample_pdf(path, two_column=True)
        pages = extract.extract_pages(path)
        assert len(pages) == 1
        txt = pages[0]["text"]
        assert txt.index("11.1 Production of Sound") < txt.index("11.2 Propagation of Sound")

        _make_sample_pdf(path, two_column=False)
        with pytest.raises(ValueError, match="scanned PDF"):
            extract.extract_pages(path)
    finally:
        if os.path.exists(path):
            os.unlink(path)


def test_chunker_overlap_and_sections():
    pages = [
        {
            "page": 1,
            "text": "11.1 Production of Sound\n"
            + " ".join(f"Sentence {i} explains how sound waves travel through air." for i in range(30)),
        }
    ]
    chunks = chunker.chunk_pages(pages, target_words=80, overlap_words=20)
    assert len(chunks) >= 2
    assert chunks[0]["section"] == "11.1 Production of Sound"
    assert chunks[0]["pages"] == [1]


def test_upload_rejects_fake_pdf():
    r = client.post("/upload", files={"file": ("notes.pdf", b"plain text not pdf", "application/pdf")})
    assert r.status_code == 400
    assert "not a real PDF" in r.json()["detail"]


def test_upload_rejects_oversized_pdf(monkeypatch):
    monkeypatch.setattr(C, "MAX_PDF_MB", 0)
    r = client.post("/upload", files={"file": ("big.pdf", b"%PDF-1.4 content", "application/pdf")})
    assert r.status_code == 413


def test_upload_rejects_scanned_pdf():
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        path = tmp.name
    try:
        _make_sample_pdf(path, two_column=False)
        with open(path, "rb") as f:
            r = client.post("/upload", files={"file": ("scan.pdf", f.read(), "application/pdf")})
        assert r.status_code == 422
    finally:
        if os.path.exists(path):
            os.unlink(path)


def test_full_upload_chat_and_images_flow():
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        path = tmp.name
    try:
        _make_sample_pdf(path, two_column=True)
        with open(path, "rb") as f:
            up = client.post("/upload", files={"file": ("Sound.pdf", f.read(), "application/pdf")})
        assert up.status_code == 200
        body = up.json()
        topic_id = body["topicId"]
        assert body["pages"] == 1
        assert body["chunks"] >= 1

        # Unknown topicId -> 404
        r404 = client.post("/chat", json={"topicId": "doesnotexist", "question": "What is sound?"})
        assert r404.status_code == 404

        # Invalid topicId -> 400
        r400 = client.post("/chat", json={"topicId": "../etc", "question": "What is sound?"})
        assert r400.status_code == 400

        # Empty / too-long question -> 422
        assert client.post("/chat", json={"topicId": topic_id, "question": "   "}).status_code == 422
        assert client.post("/chat", json={"topicId": topic_id, "question": "a" * 5001}).status_code == 422

        # Images endpoint
        imgs = client.get(f"/images/{topic_id}")
        assert imgs.status_code == 200
        assert len(imgs.json()) == 6
    finally:
        if os.path.exists(path):
            os.unlink(path)
