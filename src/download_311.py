"""311 rodent complaints 2010-2026 (NYC Open Data 76ig-c548 and erm2-nwe9), one month per request."""
import csv, io, time, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
RAW = Path(__file__).resolve().parents[1] / "data/raw"; PARTS = RAW / "rodent311_parts"
COLS = "unique_key,created_date,descriptor,incident_zip,bbl,borough,latitude,longitude,location_type,open_data_channel_type"
LIMIT = 50000
def month(ym):
    y, m = ym; f = PARTS / f"{y}-{m:02d}.csv"
    if f.exists(): return
    nxt = (y + (m == 12), m % 12 + 1); ds = "76ig-c548" if y < 2020 else "erm2-nwe9"
    q = (f"select {COLS} where complaint_type='Rodent' and created_date>='{y}-{m:02d}-01T00:00:00' "
         f"and created_date<'{nxt[0]}-{nxt[1]:02d}-01T00:00:00' limit {LIMIT}")
    url = f"https://data.cityofnewyork.us/resource/{ds}.csv?" + urllib.parse.urlencode({"$query": q})
    for i in range(10):
        try:
            b = urllib.request.urlopen(url, timeout=180).read()
            n = len(list(csv.reader(io.StringIO(b.decode())))) - 1
            assert b.startswith(b'"unique_key"') and n < LIMIT, (n, b[:80])
            f.write_bytes(b); return
        except Exception as e:
            err = e; time.sleep(min(60, 4 * 2 ** i))
    print("FAILED", ym, err, flush=True)
if __name__ == "__main__":
    PARTS.mkdir(parents=True, exist_ok=True)
    months = [(y, m) for y in range(2010, 2027) for m in range(1, 13) if (y, m) <= (2026, 11)]
    with ThreadPoolExecutor(3) as p: list(p.map(month, months))
    have = sorted(PARTS.glob("*.csv")); print(len(have), "of", len(months), "months")
    if len(have) == len(months):
        seen, n = set(), 0
        with open(RAW / "rodent311.csv", "w", newline="") as out:
            w = csv.writer(out); w.writerow(COLS.split(","))
            for f in have:
                for r in list(csv.reader(open(f, newline="")))[1:]:
                    if r[0] not in seen: seen.add(r[0]); w.writerow(r); n += 1
        print("rows", n)
