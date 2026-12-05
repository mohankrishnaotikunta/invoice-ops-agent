"""Download small samples of public invoice datasets into data/raw/ (gitignored).

    uv run python data/download.py                 (or: uv run python tasks.py download)
    uv run python data/download.py --only fatura --limit 80

These are used from Phase 4b on, to measure extraction accuracy on documents we did not create.
Each source keeps its published annotations untouched and gets a MANIFEST.json with the source
URL, license, citation and the exact files sampled. Sampling is deterministic.

Sources
- FATURA (Zenodo 10371464, CC BY 4.0): 10,000 synthetic invoice images, 50 layouts. The zip is
  690 MB, so we read only what we need: a zip keeps its table of contents at the end, and Zenodo
  supports HTTP range requests, so we fetch the table of contents and then just the sampled
  members (a few MB in total).
- MIDD (Zenodo 5113009, CC BY 4.0): the Zenodo record holds only IOB-tagged NER annotations
  (token + tag per row), NOT the scanned PDFs. We use it as a TEXT-ONLY source ("no OCR").
- CUAD v1 (Zenodo 4595826, CC BY 4.0): 510 real SEC-filed contracts. We keep five supply and
  transportation agreements (full text) to give vendors realistic, messy contracts (Phase 6). The
  zip is 106 MB, so, as with FATURA, only the chosen members are fetched.
- Kaggle "Company Documents Dataset" (ayoubcherguelaine, Apache 2.0): Northwind-based PDFs.
- Kaggle "High-Quality Invoice Images for OCR" (osamahosamabdellatif, ODbL): images + the
  published annotation rows (JSON fields and OCR text) for the sampled images.

Only a sample (default 60 documents per source) is kept in data/raw/. Full downloads go to a
temporary directory outside data/raw/ and are deleted after sampling.

Kaggle: set the KAGGLE_API_TOKEN environment variable to a token from kaggle.com > Settings >
API > "Create New Token". The `kaggle` package reads it itself; this script never prints, logs
or stores it, and redacts credential values from any error message. Without a token the Kaggle
sources are skipped with a message.
"""

import argparse
import csv
import io
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "raw"
SEED = 20261203
DEFAULT_LIMIT = 60  # documents kept per source (the plan asks for 50-100)
CREDENTIAL_VARS = ("KAGGLE_API_TOKEN", "KAGGLE_KEY")

FATURA_URL = "https://zenodo.org/api/records/10371464/files/FATURA2.zip/content"
MIDD_URL = "https://zenodo.org/api/records/5113009/files/IOB.rar/content"
CUAD_URL = "https://zenodo.org/api/records/4595826/files/CUAD_v1.zip/content"
# Chosen by hand (not sampled): supply and transportation agreements, matched to the synthetic
# vendors' products. data/load_contracts.py assigns each to a vendor.
CUAD_FILES = [
    "INTERSECTENT,INC_05_11_2020-EX-10.1-SUPPLY AGREEMENT.txt",
    "Apollo Endosurgery - Manufacturing and Supply Agreement.txt",
    "DYNAMEXINC_06_06_1996-EX-10.4-TRANSPORTATION SERVICES AGREEMENT.txt",
    "MEDIWOUNDLTD_01_15_2014-EX-10.6-SUPPLY AGREEMENT.txt",
    "VAPOTHERM, INC. - Manufacturing and Supply Agreement.txt",
]
COMPANY_DOCS = "ayoubcherguelaine/company-documents-dataset"
INVOICE_IMAGES = "osamahosamabdellatif/high-quality-invoice-images-for-ocr"
INVOICE_IMAGES_CSV = "batch_1/batch_1/batch1_1.csv"
INVOICE_IMAGES_DIR = "batch_1/batch_1/batch1_1"


def fresh_dir(path: Path) -> Path:
    """Empty a source's folder so only the current sample is left in data/raw/."""
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)
    return path


def redact(message: str) -> str:
    """Remove credential values from text before it is printed."""
    for var in CREDENTIAL_VARS:
        value = os.environ.get(var)
        if value:
            message = message.replace(value, "[REDACTED]")
    return message


class HttpRangeFile(io.RawIOBase):
    """A read-only, seekable file backed by HTTP range requests, with a one-block cache.

    `zipfile` only needs seek() and read(), so wrapping a URL in this class lets us open a remote
    zip and pull single members without downloading the whole archive.
    """

    BLOCK = 256 * 1024

    def __init__(self, url: str, client: httpx.Client) -> None:
        self.url = url
        self.client = client
        head = client.head(url, follow_redirects=True)
        head.raise_for_status()
        self.size = int(head.headers["content-length"])
        self.pos = 0
        self.bytes_fetched = 0
        self._cache = b""
        self._cache_start = 0

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        self.pos = max(0, base + offset)
        return self.pos

    def read(self, size: int = -1) -> bytes:
        if self.pos >= self.size:
            return b""
        end = self.size if size < 0 else min(self.size, self.pos + size)
        cache_end = self._cache_start + len(self._cache)
        if not (self._cache_start <= self.pos and end <= cache_end):
            # Fetch at least one block so the many small reads zipfile makes are served locally.
            fetch_end = min(self.size, max(end, self.pos + self.BLOCK))
            self._cache = self._get(self.pos, fetch_end)
            self._cache_start = self.pos
        data = self._cache[self.pos - self._cache_start : end - self._cache_start]
        self.pos += len(data)
        return data

    def readinto(self, buffer: Any) -> int:
        data = self.read(len(buffer))
        buffer[: len(data)] = data
        return len(data)

    def _get(self, start: int, end: int) -> bytes:
        response = self.client.get(
            self.url, headers={"Range": f"bytes={start}-{end - 1}"}, follow_redirects=True
        )
        if response.status_code != 206:
            raise OSError(f"server ignored the range request (HTTP {response.status_code})")
        self.bytes_fetched += len(response.content)
        return response.content


def write_manifest(target: Path, **fields: Any) -> None:
    (target / "MANIFEST.json").write_text(
        json.dumps(fields, indent=2) + "\n", encoding="utf-8", newline="\n"
    )


# ---------------------------------------------------------------- Zenodo


def fetch_fatura(limit: int, client: httpx.Client) -> str:
    target = fresh_dir(RAW_DIR / "fatura")
    remote = HttpRangeFile(FATURA_URL, client)
    archive = zipfile.ZipFile(remote)
    names = archive.namelist()
    images = sorted(n for n in names if n.lower().endswith(".jpg") and "/images/" in n.lower())
    # FATURA ships each annotation in 3 formats; keep the authors' original one.
    annotations = {
        Path(n).stem: n for n in names if "/Original_Format/" in n and n.endswith(".json")
    }
    split_file = [n for n in names if n.endswith("Strat2_Split.txt")]  # held-out layouts split

    # Spread the sample across layouts: FATURA file names start with the template id.
    by_template: dict[str, list[str]] = {}
    for name in images:
        by_template.setdefault(Path(name).stem.split("_")[0], []).append(name)
    rng = random.Random(SEED)
    sample: list[str] = []
    while len(sample) < limit and any(by_template.values()):
        for template in sorted(by_template):
            if by_template[template] and len(sample) < limit:
                pick = rng.choice(by_template[template])
                by_template[template].remove(pick)
                sample.append(pick)

    files = []
    for image in [*split_file, *sample]:
        members = [image]
        ann = annotations.get(Path(image).stem)
        if ann:
            members.append(ann)
        for member in members:
            out = target / member
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(archive.read(member))
            files.append(member)
    write_manifest(
        target,
        source="FATURA: A Multi-Layout Invoice Image Dataset (Zenodo record 10371464, v2)",
        url="https://zenodo.org/records/10371464",
        license="CC BY 4.0",
        citation="Limam, Dhiaf, Kessentini. FATURA. arXiv:2311.11856 (2023)",
        templates_in_sample=len({Path(s).stem.split("_")[0] for s in sample}),
        files=files,
    )
    return f"{len(sample)} images + annotations, {remote.bytes_fetched / 1e6:.1f} MB fetched"


def fetch_cuad(limit: int, client: httpx.Client) -> str:
    """The `limit` argument is ignored: the five agreements are chosen by name, not sampled."""
    target = fresh_dir(RAW_DIR / "cuad")
    remote = HttpRangeFile(CUAD_URL, client)
    archive = zipfile.ZipFile(remote)
    members = {Path(n).name: n for n in archive.namelist() if "full_contract_txt" in n}
    missing = [name for name in CUAD_FILES if name not in members]
    if missing:
        raise FileNotFoundError(f"not in the CUAD zip: {missing}")
    for name in CUAD_FILES:
        (target / name).write_bytes(archive.read(members[name]))
    write_manifest(
        target,
        source="Contract Understanding Atticus Dataset (CUAD) v1 (Zenodo record 4595826)",
        url="https://zenodo.org/records/4595826",
        license="CC BY 4.0",
        citation="Hendrycks, Burns, Chen, Ball. CUAD. NeurIPS Datasets and Benchmarks (2021)",
        files=CUAD_FILES,
    )
    return f"{len(CUAD_FILES)} agreements, {remote.bytes_fetched / 1e6:.1f} MB fetched"


def fetch_midd(limit: int, client: httpx.Client) -> str:
    target = fresh_dir(RAW_DIR / "midd")
    with tempfile.TemporaryDirectory() as tmp:
        rar = Path(tmp) / "IOB.rar"
        response = client.get(MIDD_URL, follow_redirects=True)
        response.raise_for_status()
        rar.write_bytes(response.content)
        # bsdtar (Windows 10+ and macOS `tar`) can read RAR; GNU tar on Linux cannot.
        if subprocess.call(["tar", "-xf", str(rar), "-C", tmp]) != 0:
            raise RuntimeError("could not extract IOB.rar: needs a RAR-capable tar (bsdtar)")
        # Sample evenly across MIDD's 4 layouts (folders Layout1..Layout4).
        by_layout: dict[str, list[Path]] = {}
        for path in sorted(Path(tmp).rglob("*.csv")):
            by_layout.setdefault(path.parent.name, []).append(path)
        rng = random.Random(SEED)
        sample: list[Path] = []
        while len(sample) < limit and any(by_layout.values()):
            for layout in sorted(by_layout):
                if by_layout[layout] and len(sample) < limit:
                    sample.append(by_layout[layout].pop(rng.randrange(len(by_layout[layout]))))
        files = []
        for path in sample:
            rel = path.relative_to(tmp)
            (target / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target / rel)
            files.append(rel.as_posix())
    write_manifest(
        target,
        source="Multi-Layout Invoice Document Dataset (MIDD), Zenodo record 5113009",
        url="https://zenodo.org/record/5113009",
        license="CC BY 4.0",
        citation="Baviskar, Ahirrao, Kotecha. Data 6(7):78 (2021), doi:10.3390/data6070078",
        modality="text only - NO OCR",
        note="The Zenodo record contains IOB-tagged tokens (Text,Tag rows), not the scanned PDFs. "
        "Extraction is measured on the re-joined token text: it tests reading, not OCR.",
        files=files,
    )
    return f"{len(files)} IOB annotation files (text only, no OCR)"


# ---------------------------------------------------------------- Kaggle


def kaggle_credentials_present() -> bool:
    """KAGGLE_API_TOKEN is the supported way. The older credential forms the kaggle package
    still accepts (username + key, or a token file in ~/.kaggle) are recognised too."""
    home = Path.home() / ".kaggle"
    return bool(
        os.environ.get("KAGGLE_API_TOKEN")
        or (os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"))
        or (home / "access_token").exists()
        or (home / "kaggle.json").exists()
    )


def kaggle_api() -> Any:
    """An authenticated Kaggle client. The library reads KAGGLE_API_TOKEN itself."""
    from kaggle.api.kaggle_api_extended import KaggleApi  # imported late: optional source

    api = KaggleApi()
    api.authenticate()
    return api


def fetch_company_documents(limit: int) -> str:
    target = fresh_dir(RAW_DIR / "company_documents")
    with tempfile.TemporaryDirectory() as tmp:  # the full download never lands in data/raw/
        kaggle_api().dataset_download_files(COMPANY_DOCS, path=tmp, quiet=True, unzip=True)
        full = Path(tmp)
        invoices = sorted(p for p in full.rglob("*.pdf") if "invoice" in str(p).lower())
        orders = sorted(p for p in full.rglob("*.pdf") if "purchase" in str(p).lower())
        rng = random.Random(SEED)
        # Mostly invoices (what we extract), plus some purchase orders for contrast.
        n_orders = min(limit // 4, len(orders))
        sample = rng.sample(invoices, min(limit - n_orders, len(invoices)))
        sample += rng.sample(orders, n_orders)
        files = []
        for path in sample:
            rel = path.relative_to(full)
            (target / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target / rel)
            files.append(rel.as_posix())
    write_manifest(
        target,
        source="Company Documents Dataset (Kaggle)",
        url=f"https://www.kaggle.com/datasets/{COMPANY_DOCS}",
        license="Apache 2.0",
        citation="Ayoub Cherguelaine, Company Documents Dataset, Kaggle (2024)",
        files=files,
    )
    return f"{len(files)} PDFs ({len(files) - n_orders} invoices, {n_orders} purchase orders)"


def fetch_invoice_images(limit: int) -> str:
    target = fresh_dir(RAW_DIR / "invoice_images_ocr")
    api = kaggle_api()
    with tempfile.TemporaryDirectory() as tmp:
        api.dataset_download_file(INVOICE_IMAGES, INVOICE_IMAGES_CSV, path=tmp, quiet=True)
        csv_path = next(Path(tmp).rglob("*.csv"))
        with csv_path.open(encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            columns = list(reader.fieldnames or [])
            rows = list(reader)
    # Sample from the images the CSV actually annotates; keep their rows unchanged.
    rng = random.Random(SEED)
    sample = sorted(rng.sample(rows, min(limit, len(rows))), key=lambda r: r["File Name"])
    with (target / "annotations_sample.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(sample)
    images = target / "images"
    for row in sample:
        member = f"{INVOICE_IMAGES_DIR}/{row['File Name']}"
        api.dataset_download_file(INVOICE_IMAGES, member, path=str(images), quiet=True)
    # The library mirrors the dataset's folders; flatten to images/<file>.
    for path in list(images.rglob("*.jpg")):
        if path.parent != images:
            path.replace(images / path.name)
    for folder in sorted((p for p in images.rglob("*") if p.is_dir()), reverse=True):
        folder.rmdir()
    files = ["annotations_sample.csv"] + [f"images/{r['File Name']}" for r in sample]
    missing = [f for f in files if not (target / f).exists()]
    if missing:
        raise RuntimeError(f"{len(missing)} sampled files missing after download: {missing[:3]}")
    write_manifest(
        target,
        source="High-Quality Invoice Images for OCR (Kaggle), batch_1",
        url=f"https://www.kaggle.com/datasets/{INVOICE_IMAGES}",
        license="Open Database License (ODbL)",
        citation="Osama Hosam Abdellatif, High-Quality Invoice Images for OCR, Kaggle",
        note=f"annotations_sample.csv holds the published rows of {INVOICE_IMAGES_CSV} "
        "(File Name, Json Data, OCRed Text) for the sampled images only, unchanged.",
        files=files,
    )
    return f"{len(sample)} images + their published annotation rows"


# ---------------------------------------------------------------- main


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT, help="documents per source")
    parser.add_argument(
        "--only",
        choices=["fatura", "midd", "cuad", "company_documents", "invoice_images"],
        nargs="*",
    )
    args = parser.parse_args()
    wanted = set(args.only or ["fatura", "midd", "cuad", "company_documents", "invoice_images"])

    client = httpx.Client(timeout=120)
    jobs: dict[str, tuple[bool, Callable[[], str]]] = {
        "fatura": (False, lambda: fetch_fatura(args.limit, client)),
        "midd": (False, lambda: fetch_midd(args.limit, client)),
        "cuad": (False, lambda: fetch_cuad(args.limit, client)),
        "company_documents": (True, lambda: fetch_company_documents(args.limit)),
        "invoice_images": (True, lambda: fetch_invoice_images(args.limit)),
    }
    failures = 0
    for name, (needs_kaggle, job) in jobs.items():
        if name not in wanted:
            continue
        if needs_kaggle and not kaggle_credentials_present():
            print(f"[skip] {name}: no Kaggle credentials; set KAGGLE_API_TOKEN (see docstring)")
            continue
        try:
            print(f"[ok]   {name}: {job()}")
        except Exception as exc:  # report and continue with the other sources
            failures += 1
            print(f"[fail] {name}: {exc.__class__.__name__}: {redact(str(exc))}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
