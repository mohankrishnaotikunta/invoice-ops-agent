"""The invoice endpoints, with the database and LLM dependencies pointed at test doubles."""

import io
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import Engine
from sqlalchemy.orm import Session

from app import ocr
from app.db import session_scope
from app.extract import read_pdf_text
from app.main import app, get_llm, get_session, get_vision_llm
from app.ocr import PageText
from data.seed import seed
from tests.fakes import ScriptedLLM
from tests.integration.test_invoices import make_pdf, reply


@pytest.fixture
def client(engine: Engine) -> Iterator[TestClient]:
    with session_scope(engine) as session:
        seed(session)

    def session_override() -> Iterator[Session]:
        with Session(engine) as session:
            yield session

    app.dependency_overrides[get_session] = session_override
    app.dependency_overrides[get_llm] = lambda: ScriptedLLM(reply(), reply())
    app.dependency_overrides[get_vision_llm] = lambda: None
    try:
        with TestClient(app) as test_client:
            yield test_client
    finally:
        app.dependency_overrides.clear()


def test_upload_then_get(client: TestClient, tmp_path: Path) -> None:
    files = {"file": ("inv.pdf", make_pdf(tmp_path), "application/pdf")}
    created = client.post("/invoices", files=files)
    assert created.status_code == 201
    body = created.json()
    assert body["status"] == "extracted"
    assert body["total"] == "840.00"  # money as an exact string
    assert body["lines"][0]["sku"] == "GLV-NIT-M"

    fetched = client.get(f"/invoices/{body['id']}")
    assert fetched.status_code == 200
    assert fetched.json()["invoice_number"] == "INV-04242"


def test_same_file_twice_is_409_with_original_id(client: TestClient, tmp_path: Path) -> None:
    data = make_pdf(tmp_path)
    first = client.post("/invoices", files={"file": ("a.pdf", data, "application/pdf")})
    second = client.post("/invoices", files={"file": ("b.pdf", data, "application/pdf")})
    assert second.status_code == 409
    assert second.json()["detail"]["invoice_id"] == first.json()["id"]


def test_unsupported_file_type_is_415(client: TestClient) -> None:
    response = client.post("/invoices", files={"file": ("a.txt", b"hello", "text/plain")})
    assert response.status_code == 415
    # The name doesn't matter, the content does: HTML named .pdf is still refused.
    response = client.post("/invoices", files={"file": ("a.pdf", b"<html>", "application/pdf")})
    assert response.status_code == 415


def test_scanned_image_upload_is_ocrd_and_extracted(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A JPEG scan goes through OCR (stubbed here with the invoice's text) and extraction."""
    printed = read_pdf_text(make_pdf(tmp_path))
    monkeypatch.setattr(
        ocr, "ocr_image", lambda image: PageText(printed, "ocr", 92, word_count=40, image=image)
    )
    buffer = io.BytesIO()
    Image.new("RGB", (850, 1100), "white").save(buffer, format="JPEG")
    files = {"file": ("scan.jpg", buffer.getvalue(), "image/jpeg")}
    created = client.post("/invoices", files=files)
    assert created.status_code == 201
    assert created.json()["status"] == "extracted"
    assert created.json()["invoice_number"] == "INV-04242"


def test_unknown_invoice_is_404(client: TestClient) -> None:
    assert client.get("/invoices/999999").status_code == 404
