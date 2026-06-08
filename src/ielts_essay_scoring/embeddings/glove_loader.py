"""Load pretrained GloVe vectors as Gensim KeyedVectors."""

from __future__ import annotations

import zipfile
from pathlib import Path
from urllib.request import urlretrieve

from gensim.models import KeyedVectors

GLOVE_6B_300D_URL = "https://nlp.stanford.edu/data/glove.6B.zip"
GLOVE_TXT_NAME = "glove.6B.300d.txt"


def load_glove_txt(txt_path: Path, limit: int = 0) -> KeyedVectors:
    """Load GloVe .txt into KeyedVectors (binary=False word2vec format)."""
    if limit > 0:
        return _load_glove_limited(txt_path, limit)
    return KeyedVectors.load_word2vec_format(str(txt_path), binary=False, no_header=True)


def _load_glove_limited(txt_path: Path, limit: int) -> KeyedVectors:
    tmp = txt_path.parent / f"_glove_limit_{limit}.txt"
    if not tmp.exists():
        lines: list[str] = []
        with txt_path.open(encoding="utf-8") as fh:
            for i, line in enumerate(fh):
                if i >= limit:
                    break
                lines.append(line)
        tmp.write_text("".join(lines), encoding="utf-8")
    return KeyedVectors.load_word2vec_format(str(tmp), binary=False, no_header=True)


def save_keyed_vectors(kv: KeyedVectors, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    kv.save(str(path))


def load_or_convert_glove(
    txt_path: Path,
    kv_path: Path,
    *,
    download: bool = False,
    raw_zip_path: Path | None = None,
) -> KeyedVectors:
    """Return cached KeyedVectors; convert from txt if needed."""
    if kv_path.exists():
        return KeyedVectors.load(str(kv_path))
    if not txt_path.exists() and download:
        _download_glove_300d(txt_path, raw_zip_path)
    if not txt_path.exists():
        raise FileNotFoundError(
            f"GloVe file not found at {txt_path}. Run scripts/load_glove.py --download "
            "or place glove.6B.300d.txt manually under data/raw/."
        )
    kv = load_glove_txt(txt_path)
    save_keyed_vectors(kv, kv_path)
    return kv


def _download_glove_300d(txt_path: Path, raw_zip_path: Path | None = None) -> None:
    txt_path.parent.mkdir(parents=True, exist_ok=True)
    zip_path = raw_zip_path or txt_path.parent / "glove.6B.zip"
    if not zip_path.exists():
        urlretrieve(GLOVE_6B_300D_URL, zip_path)
    with zipfile.ZipFile(zip_path) as zf:
        with zf.open(GLOVE_TXT_NAME) as src, txt_path.open("wb") as dst:
            dst.write(src.read())
