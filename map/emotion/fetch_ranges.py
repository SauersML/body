"""Network only, no processing: fetch zip byte ranges listed in ranges TSV into OUT_DIR/<id>.bin.
python3 fetch_ranges.py URL RANGES_TSV OUT_DIR [THREADS]"""
import sys, os, subprocess
from concurrent.futures import ThreadPoolExecutor
url, tsv, out = sys.argv[1], sys.argv[2], sys.argv[3]; nt = int(sys.argv[4]) if len(sys.argv) > 4 else 10
os.makedirs(out, exist_ok=True)
rows = [l.split("\t") for l in open(tsv).read().splitlines() if l]


def get(r):
    sid, a, b = r[0], int(r[1]), int(r[2]); dst = os.path.join(out, sid + ".bin")
    if os.path.exists(dst) and os.path.getsize(dst) == b - a + 1: return 0
    for _ in range(4):
        subprocess.run(["curl", "-s", "-L", "--max-time", "600", "-r", f"{a}-{b}", "-o", dst + ".part", url])
        if os.path.exists(dst + ".part") and os.path.getsize(dst + ".part") == b - a + 1:
            os.rename(dst + ".part", dst); return 0
    return 1


with ThreadPoolExecutor(nt) as ex:
    fails = 0
    for k, rc in enumerate(ex.map(get, rows)):
        fails += rc
        if k % 50 == 0: print(k, "done", fails, "failed", flush=True)
print("FINISHED", len(rows), "failed", fails, flush=True)
