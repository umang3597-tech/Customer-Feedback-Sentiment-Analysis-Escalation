"""Load publisher archive, validate and partition customer feedback."""

import hashlib
import re
import zipfile

import pandas as pd
from sklearn.model_selection import train_test_split

from src.utils.paths import ROOT, config

ARCHIVE = ROOT / "data/raw/original_uci_331.zip"
FILES = {"amazon": "amazon_cells_labelled.txt", "yelp": "yelp_labelled.txt"}


def clean_text(text):
    """Preserve sentiment cues and apostrophes while stripping common identifiers."""
    text = str(text).lower().strip()
    text = re.sub(r"https?://\S+", "[url]", text)
    text = re.sub(r"\b[\w.+-]+@[\w.-]+\.\w+\b", "[email]", text)
    text = re.sub(r"\b(?:\d[ -]?){7,19}\b", "[number]", text)
    return " ".join(text.split())


def quality_frame(frame):
    """Reject invalid labels, empty text and conflicting or duplicated messages."""
    if not {"text", "label", "source"}.issubset(frame.columns):
        raise ValueError("Expected text, label, source")
    d = frame[["text", "label", "source"]].copy()
    initial = len(d)
    missing = d.isna().sum().to_dict()
    d = d.dropna()
    d["label"] = pd.to_numeric(d.label, errors="coerce")
    d["text"] = d.text.map(clean_text)
    d["source"] = d.source.astype(str).str.strip().str.lower()
    d = d[d.label.isin([0, 1]) & d.text.str.len().between(2, 2000) & d.source.str.len().between(1, 60)]
    d["label"] = d.label.astype(int)
    conflict = d.groupby("text").label.nunique()
    d = d[~d.text.isin(conflict[conflict > 1].index)]
    duplicate = int(d.duplicated("text").sum())
    d = d.drop_duplicates("text").reset_index(drop=True)
    return d, {
        "raw_rows": initial,
        "clean_rows": len(d),
        "missing": {k: int(v) for k, v in missing.items()},
        "duplicates_removed": duplicate,
        "conflicting_texts": int((conflict > 1).sum()),
        "removed_total": initial - len(d),
    }


def load_raw():
    """Parse Amazon product and Yelp restaurant reviews only; omit entertainment reviews."""
    values = []
    with zipfile.ZipFile(ARCHIVE) as z:
        for source, f in FILES.items():
            data = z.read("sentiment labelled sentences/" + f).decode("utf-8")
            for line in data.splitlines():
                if not line.strip():
                    continue
                text, label = line.rsplit("\t", 1)
                values.append({"text": text, "label": int(label.strip()), "source": source})
    return pd.DataFrame(values)


def split_data(d=None):
    """Deduplicate before deterministic stratified 64/16/20 splitting."""
    raw = load_raw() if d is None else d
    clean, q = quality_frame(raw)
    stratum = clean.source + "_" + clean.label.astype(str)
    dev, test = train_test_split(clean, test_size=0.2, random_state=config()["seed"], stratify=stratum)
    train, val = train_test_split(
        dev,
        test_size=0.2,
        random_state=config()["seed"],
        stratify=dev.source + "_" + dev.label.astype(str),
    )
    q.update(
        {
            "train": len(train),
            "validation": len(val),
            "test": len(test),
            "file_sha256": hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() if d is None else None,
            "class_counts": {str(k): int(v) for k, v in clean.label.value_counts().items()},
            "source_counts": {str(k): int(v) for k, v in clean.source.value_counts().items()},
        }
    )
    return (
        train.reset_index(drop=True),
        val.reset_index(drop=True),
        test.reset_index(drop=True),
        q,
    )
