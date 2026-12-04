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
- MIDD (Zenodo 5113009, CC BY 4.0): the Zenodo record holds the IOB-tagged NER annotations
  (IOB.rar). It does NOT include the scanned PDFs.
- Kaggle "Company Documents Dataset" (ayoubcherguelaine, Apache 2.0): Northwind-based PDFs.
- Kaggle "High-Quality Invoice Images for OCR" (osamahosamabdellatif, ODbL): images + the
  batch_1 annotation CSV.
Kaggle needs an API token (~/.kaggle/kaggle.json, ~/.kaggle/access_token, or KAGGLE_USERNAME +
KAGGLE_KEY / KAGGLE_API_TOKEN). Without one, the Kaggle sources are skipped with a message.
"""

import argparse
import io
import json
import os
import random
import shutil
import subprocess
import sys
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "raw"
SEED = 20261203
DEFAULT_LIMIT = 60

FATURA_URL = "https://zenodo.org/api/records/10371464/files/FATURA2.zip/content"
MIDD_URL = "https://zenodo.org/api/records/5113009/files/IOB.rar/content"
COMPANY_DOCS = "ayoubcherguelaine/company-documents-dataset"
INVOICE_IMAGES = "osamahosamabdellatif/high-quality-invoice-images-for-ocr"
INVOICE_IMAGES_CSV = "batch_1/batch_1/batch1_1.csv"
INVOICE_IMAGES_DIR = "batch_1/batch_1/batch1_1"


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
    target = RAW_DIR / "fatura"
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


def fetch_midd(client: httpx.Client) -> str:
    target = RAW_DIR / "midd"
    target.mkdir(parents=True, exist_ok=True)
    rar = target / "IOB.rar"
    response = client.get(MIDD_URL, follow_redirects=True)
    response.raise_for_status()
    rar.write_bytes(response.content)
    # bsdtar (Windows 10+ and macOS `tar`) can read RAR; GNU tar on Linux cannot.
    extracted = subprocess.call(["tar", "-xf", str(rar), "-C", str(target)]) == 0
    write_manifest(
        target,
        source="Multi-Layout Invoice Document Dataset (MIDD), Zenodo record 5113009",
        url="https://zenodo.org/record/5113009",
        license="CC BY 4.0",
        citation="Baviskar, Ahirrao, Kotecha. Data 6(7):78 (2021), doi:10.3390/data6070078",
        note="The Zenodo record contains IOB-tagged text annotations only, not the scanned PDFs.",
        files=["IOB.rar"],
        extracted=extracted,
    )
    status = "extracted" if extracted else "kept as IOB.rar (no RAR-capable tar found)"
    return f"IOB annotations {status}"


# ---------------------------------------------------------------- Kaggle


def kaggle_credentials_present() -> bool:
    home = Path.home() / ".kaggle"
    return bool(
        (os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"))
        or os.environ.get("KAGGLE_API_TOKEN")
        or (home / "kaggle.json").exists()
        or (home / "access_token").exists()
    )


def kaggle(*args: str) -> None:
    exe = shutil.which("kaggle")
    if exe is None:
        raise RuntimeError("kaggle CLI not found (it is a dev dependency: run `uv sync`)")
    subprocess.run([exe, *args], check=True, stdout=subprocess.DEVNULL)


def fetch_company_documents(limit: int) -> str:
    target = RAW_DIR / "company_documents"
    full = target / "_full"
    kaggle("datasets", "download", "-d", COMPANY_DOCS, "-p", str(full), "--unzip", "--quiet")
    invoices = sorted(p for p in full.rglob("*.pdf") if "invoice" in str(p).lower())
    orders = sorted(p for p in full.rglob("*.pdf") if "purchase" in str(p).lower())
    rng = random.Random(SEED)
    sample = rng.sample(invoices, min(limit, len(invoices)))
    sample += rng.sample(orders, min(limit // 4, len(orders)))
    files = []
    for path in sample:
        rel = path.relative_to(full)
        out = target / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, out)
        files.append(rel.as_posix())
    shutil.rmtree(full)
    write_manifest(
        target,
        source="Company Documents Dataset (Kaggle)",
        url=f"https://www.kaggle.com/datasets/{COMPANY_DOCS}",
        license="Apache 2.0",
        citation="Ayoub Cherguelaine, Company Documents Dataset, Kaggle (2024)",
        files=files,
    )
    return f"{len(files)} PDFs"


def fetch_invoice_images(limit: int) -> str:
    target = RAW_DIR / "invoice_images_ocr"
    target.mkdir(parents=True, exist_ok=True)
    kaggle("datasets", "download", INVOICE_IMAGES, "-f", INVOICE_IMAGES_CSV, "-p", str(target))
    # The CSV annotates batch1_1's images, which are numbered batch1-0001.jpg onwards.
    rng = random.Random(SEED)
    numbers = sorted(rng.sample(range(1, 501), limit))
    files = [Path(INVOICE_IMAGES_CSV).name]
    for n in numbers:
        member = f"{INVOICE_IMAGES_DIR}/batch1-{n:04d}.jpg"
        kaggle("datasets", "download", INVOICE_IMAGES, "-f", member, "-p", str(target))
        files.append(Path(member).name)
    write_manifest(
        target,
        source="High-Quality Invoice Images for OCR (Kaggle), batch_1 with annotations",
        url=f"https://www.kaggle.com/datasets/{INVOICE_IMAGES}",
        license="Open Database License (ODbL)",
        citation="Osama Hosam Abdellatif, High-Quality Invoice Images for OCR, Kaggle",
        files=files,
    )
    return f"{limit} images + annotation CSV"


# ---------------------------------------------------------------- main


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT, help="documents per source")
    parser.add_argument(
        "--only", choices=["fatura", "midd", "company_documents", "invoice_images"], nargs="*"
    )
    args = parser.parse_args()
    wanted = set(args.only or ["fatura", "midd", "company_documents", "invoice_images"])

    client = httpx.Client(timeout=120)
    jobs: dict[str, tuple[bool, Callable[[], str]]] = {
        "fatura": (False, lambda: fetch_fatura(args.limit, client)),
        "midd": (False, lambda: fetch_midd(client)),
        "company_documents": (True, lambda: fetch_company_documents(args.limit)),
        "invoice_images": (True, lambda: fetch_invoice_images(args.limit)),
    }
    failures = 0
    for name, (needs_kaggle, job) in jobs.items():
        if name not in wanted:
            continue
        if needs_kaggle and not kaggle_credentials_present():
            print(f"[skip] {name}: no Kaggle credentials (see the docstring of data/download.py)")
            continue
        try:
            print(f"[ok]   {name}: {job()}")
        except Exception as exc:  # report and continue with the other sources
            failures += 1
            print(f"[fail] {name}: {exc.__class__.__name__}: {exc}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
