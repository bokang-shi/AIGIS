from paths24 import G, N, pin
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
R = N / "reviewed24"
P = G / "full"
SIZE = 20429
KEY = "aa8a70f71fe1c5a18bdcff89775e0eff44031f172fc5b9d4b977781e1281a8ec"


def write(name, **fields):
    name.parent.mkdir(parents=True, exist_ok=True)
    temp = name.with_suffix(".partial")
    with temp.open("wb") as f:
        np.savez(f, **fields)
    temp.replace(name)


def load(name, *keys):
    with np.load(pin(name), allow_pickle=False) as z:
        return {k: z[k] for k in (keys or z.files)}
