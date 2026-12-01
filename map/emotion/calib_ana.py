"""Re-run noask_ana.py on every cal/s* states dir (CPU) and tabulate how often each null gives p < .05 for the primary cell.
python calib_ana.py"""
import glob
import json
import os
import subprocess
import sys

H = os.path.dirname(os.path.abspath(__file__))
rows = []
for d in sorted(glob.glob(os.path.join(H, "cal/s*")), key=lambda x: int(x.rsplit("s", 1)[1])):
    if not os.path.exists(d + "/inject.npz"):
        continue
    subprocess.run([sys.executable, "noask_ana.py", d, "data/human_v2", d + "/r2.json"], cwd=H, check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    c = json.load(open(d + "/r2.json"))["cells"]["L30_mean"]
    rows.append((os.path.basename(d), c["mean_r"], c["p_shuffled_layout"], c["p_random_dirs"], c["p_label_perm"]))
    print(*rows[-1], flush=True)
n = len(rows)
for j, nm in ((2, "layout"), (3, "random_dirs"), (4, "label_perm")):
    print(nm, "p<.05 in", sum(r[j] < 0.05 for r in rows), "of", n)
