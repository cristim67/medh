"""Scrie setul public versionat (data/public): ce le trebuie pașilor 08–13 și notebook-ului, fără EM-DAT.

EM-DAT nu are voie să fie redistribuit → coloanele emdat_* rămân în tabel, dar goale. Rezultatele care
depind de ele (oamenii afectați) nu se pot reface din setul public.
Rulare: uv run python pipeline/export_public.py   (după 07)
"""
import shutil

import pandas as pd

from config import ROOT

SRC, DST = ROOT / "data" / "interim", ROOT / "data" / "public"
DST.mkdir(exist_ok=True)
df = pd.read_csv(SRC / "aligned.csv")
emdat = [c for c in df.columns if c.startswith("emdat")]
assert emdat, "nu găsesc coloanele EM-DAT"
df[emdat] = pd.NA
df.to_csv(DST / "aligned.csv", index=False)
for f in ("text_features.csv", "text_bge_m3.npy", "ems_thumbnails.json"):  # ultimul: scris de pasul 13
    if (SRC / f).exists():
        shutil.copy(SRC / f, DST / f)
print("scris", DST, "· coloane EM-DAT golite:", emdat)
