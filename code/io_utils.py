"""Read the rig's .xlsx exports.

openpyxl fails on these files' stylesheet, so the sheet XML is parsed directly.
Columns: free tests -> AZ ; forced tests -> AZ, Force.
"""
import re
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FREE_DIR = ROOT / "Free Vibration"
FORCED_DIR = ROOT / "Forced Vibration"


def read_xlsx(path):
    """Return {column_name: np.ndarray} from a single-sheet rig export."""
    xml = zipfile.ZipFile(path).read("xl/worksheets/sheet1.xml").decode("utf8")
    rows = re.findall(r"<row[^>]*>(.*?)</row>", xml, re.S)
    header = re.findall(r"<t>(.*?)</t>", rows[0])
    cols = {h: [] for h in header}
    letters = [chr(ord("A") + i) for i in range(len(header))]
    for r in rows[1:]:
        cells = dict(re.findall(r'<c r="([A-Z]+)\d+"[^>]*>(?:<v>(.*?)</v>)?', r))
        for h, L in zip(header, letters):
            v = cells.get(L)
            try:
                cols[h].append(float(v))
            except (TypeError, ValueError):
                cols[h].append(np.nan)
    return {h: np.asarray(v) for h, v in cols.items()}


def load_all():
    free = {p.stem: read_xlsx(p) for p in sorted(FREE_DIR.glob("*.xlsx"), key=_runno)}
    forced = {p.stem: read_xlsx(p) for p in sorted(FORCED_DIR.glob("*.xlsx"), key=_runno)}
    return free, forced


def _runno(p):
    return int(re.findall(r"T(\d+)", p.stem)[0])
