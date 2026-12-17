"""Utilitarios compartilhados pelos scripts download_*.py.

Baixa arquivos de URLs fixas (espelhos publicos fixados em um commit),
confere o sha256 e e idempotente: se o arquivo ja existe com o hash certo,
nao baixa de novo. Os arquivos baixados sao dados nao confiaveis: nunca
sao executados, so lidos.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import sys
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"


def sha256_of(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def fetch(url: str, dest: Path, sha256: str | None, retries: int = 3) -> Path:
    """Baixa ``url`` para ``dest`` se necessario e confere o ``sha256``."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and (sha256 is None or sha256_of(dest) == sha256):
        print(f"ok (ja existe) {dest.relative_to(ROOT)}")
        return dest
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        fd, tmp = tempfile.mkstemp(dir=dest.parent, prefix=".part-")
        os.close(fd)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "degrada-data-fetch"})
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as out:
                shutil.copyfileobj(r, out, 1 << 20)
            got = sha256_of(Path(tmp))
            if sha256 is not None and got != sha256:
                raise RuntimeError(f"sha256 diferente para {url}: {got} != {sha256}")
            os.replace(tmp, dest)
            print(f"baixado {dest.relative_to(ROOT)} sha256={got}")
            return dest
        except Exception as e:  # noqa: BLE001
            last_err = e
            print(f"tentativa {attempt} falhou para {url}: {e}", file=sys.stderr)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
    raise RuntimeError(f"falha ao baixar {url}") from last_err


def fetch_all(manifest: dict[str, str], base_url: str, dest_dir: Path) -> None:
    """``manifest`` mapeia caminho relativo (no repo espelho) -> sha256."""
    for rel, digest in manifest.items():
        fetch(f"{base_url}/{rel}", dest_dir / Path(rel).name, digest)
