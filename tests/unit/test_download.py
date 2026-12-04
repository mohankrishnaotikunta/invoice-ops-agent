"""data/download.py: the range-reading zip trick and the Kaggle credential check, no network."""

import io
import random
import zipfile
from pathlib import Path

import httpx
import pytest

from data.download import HttpRangeFile, kaggle_credentials_present, redact


def make_zip() -> bytes:
    """~10 MB of incompressible members, so 'fetched less than the archive' means something."""
    rng = random.Random(0)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_STORED) as zf:
        for i in range(50):
            zf.writestr(f"images/doc_{i}.bin", f"document {i} ".encode() + rng.randbytes(200_000))
    return buffer.getvalue()


def range_server(blob: bytes, honour_ranges: bool = True) -> tuple[httpx.Client, list[str]]:
    requested: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "HEAD":
            return httpx.Response(200, headers={"content-length": str(len(blob))})
        header = request.headers.get("range")
        requested.append(header or "")
        if not header or not honour_ranges:
            return httpx.Response(200, content=blob)
        start, end = (int(x) for x in header.removeprefix("bytes=").split("-"))
        return httpx.Response(206, content=blob[start : end + 1])

    return httpx.Client(transport=httpx.MockTransport(handler)), requested


def test_reads_one_member_without_downloading_the_archive() -> None:
    blob = make_zip()
    client, _ = range_server(blob)
    remote = HttpRangeFile("https://example.test/big.zip", client)

    archive = zipfile.ZipFile(remote)
    assert archive.read("images/doc_7.bin").startswith(b"document 7 ")
    assert remote.bytes_fetched < len(blob) / 10


def test_server_without_range_support_is_an_error() -> None:
    client, _ = range_server(make_zip(), honour_ranges=False)
    remote = HttpRangeFile("https://example.test/big.zip", client)
    with pytest.raises(OSError, match="range"):
        remote.read(100)


@pytest.mark.parametrize(
    ("env", "files", "expected"),
    [
        ({}, [], False),
        ({"KAGGLE_USERNAME": "u", "KAGGLE_KEY": "k"}, [], True),
        ({"KAGGLE_USERNAME": "u"}, [], False),  # half a credential is no credential
        ({"KAGGLE_API_TOKEN": "t"}, [], True),
        ({}, ["kaggle.json"], True),
        ({}, ["access_token"], True),
    ],
)
def test_kaggle_credentials_detection(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    env: dict[str, str],
    files: list[str],
    expected: bool,
) -> None:
    for var in ("KAGGLE_USERNAME", "KAGGLE_KEY", "KAGGLE_API_TOKEN"):
        monkeypatch.delenv(var, raising=False)
    for var, value in env.items():
        monkeypatch.setenv(var, value)
    (tmp_path / ".kaggle").mkdir()
    for name in files:
        (tmp_path / ".kaggle" / name).write_text("{}")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    assert kaggle_credentials_present() is expected


def test_redact_removes_credential_values(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KAGGLE_API_TOKEN", "KGAT_not_a_real_token_123")
    message = "401 for url ...?token=KGAT_not_a_real_token_123 (bad credentials)"
    assert "KGAT_not_a_real_token_123" not in redact(message)
    assert "[REDACTED]" in redact(message)
