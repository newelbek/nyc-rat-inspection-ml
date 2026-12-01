"""Download the full raw tables (streamed to disk, low memory).

  rodent : NYC Open Data p937-wjvj, bulk CSV export
  pluto  : NYC Department of City Planning, PLUTO 26v3 CSV zip
Usage: python src/download_data.py
"""
import csv, shutil, time, urllib.request, zipfile
from pathlib import Path
RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
SOURCES = {
    "rodent.csv": "https://data.cityofnewyork.us/api/v3/views/p937-wjvj/export.csv?accessType=DOWNLOAD",
    "pluto.zip": "https://s-media.nyc.gov/agencies/dcp/assets/files/zip/data-tools/bytes/pluto/nyc_pluto_26v3_csv.zip",
}
def fetch(name, url, tries=5):
    out = RAW / name
    if out.exists(): print(name, "already there"); return
    tmp = out.with_suffix(out.suffix + ".part")
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 20)
            tmp.rename(out); print(name, out.stat().st_size, "bytes", flush=True); return
        except Exception as e:
            print(name, "retry", i, e, flush=True); time.sleep(10 * (i + 1))
    raise SystemExit("could not download " + name)
def count(path):
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        r = csv.reader(f); head = next(r); n = bad = 0
        for row in r:
            n += 1; bad += len(row) != len(head)
    print(path.name, n, "rows,", len(head), "columns,", bad, "malformed"); print(head)
if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)
    for k, v in SOURCES.items(): fetch(k, v)
    with zipfile.ZipFile(RAW / "pluto.zip") as z:
        print(z.namelist())
        for m in z.namelist():
            if m.lower().endswith(".csv") and "pluto" in m.lower():
                with z.open(m) as s, open(RAW / "pluto.csv", "wb") as d: shutil.copyfileobj(s, d, 1 << 20)
    for n in ("rodent.csv", "pluto.csv"): count(RAW / n)
