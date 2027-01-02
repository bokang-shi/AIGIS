"""Read only the provisioned history and model banks in the isolated worker."""

import hashlib, os, json, time
from pathlib import Path
import numpy as np
import pandas as pd

N = Path(os.environ["AIGIS_DISCOVERY_DATA"])
EVIDENCE = Path(os.environ["AIGIS_DISCOVERY_EVIDENCE"])
B = N.parent
A = N / "inputs"
E = B / "phase12_expansion_2026-12-16"
P7 = B / "phase7/2026-12-10/iteration2/tables"
G = B / "phase18_2026-12-25/registry"
V = Path(os.environ["AIGIS_DISCOVERY_INSTALLATION"])
JOB = Path(os.environ["AIGIS_DISCOVERY_JOB"])
PINS = {P7 / "allowed_reference.tsv.gz": "041b0fd9cdc40938a691d7764c43cae80a740bfca1a1454dd013e4a03f225ba1"}
SOURCES = {}


def sha(f):
    with open(f, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pin(p):
    name = str(p.relative_to(B)) if p.is_relative_to(B) else str(p)
    if name not in SOURCES:
        sig = sha(p)
        if p in PINS and sig != PINS[p]:
            raise ValueError(p)
        SOURCES[name] = sig
    return p


def read(p, *keys):
    with np.load(pin(p), allow_pickle=False) as f:
        return {k: f[k] for k in keys}


def get(p, k):
    return read(p, k)[k]


def table(p, cols=None, **kwargs):
    frame = pd.read_table(pin(p), usecols=cols, keep_default_na=False, quoting=3, **kwargs)
    if (p == A / "study_docs.tsv.gz" and "publication_id" in frame and "doc" in frame
            and os.environ.get("AIGIS_DISCOVERY_DEPLOYMENT")):
        # Display only. Preserve the source roster, keys, exclusion gates and signs.
        from workspace.supplement import registration_closure
        for doc, (old, new) in registration_closure().get("citations", {}).items():
            use = frame["doc"].eq(doc)
            if use.sum() != 1 or not frame.loc[use, "publication_id"].eq(old).all():
                raise ValueError("Publication correction does not match the installed roster.")
            frame.loc[use, "publication_id"] = new
    return frame


def put(p, x):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".working")
    tmp.write_text(
        json.dumps(x, indent=2, default=lambda i: i.item() if isinstance(i, np.generic) else str(i)) + "\n",
        encoding="utf8",
    )
    tmp.replace(p)


def save(p, d):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".scratch")
    d.to_csv(
        tmp,
        sep="\t",
        index=False,
        lineterminator="\n",
        compression={"method": "gzip", "compresslevel": 3, "mtime": 0} if p.name.endswith(".gz") else None,
    )
    tmp.replace(p)


def mark(*words):
    print(time.strftime("%H:%M:%S"), *words, flush=True)
