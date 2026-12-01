"""Null calibration on random-weight models (CPU): python calib.py N_SEEDS. Each seed: tiny random Qwen3 (noask_gpu.py --check),
then noask_ana.py; collects the cells' mean r and p. A calibrated test gives p < .05 in ~5% of seeds."""
import json
import os
import subprocess
import sys

PY = sys.executable; H = os.path.dirname(os.path.abspath(__file__))
rows = []
for k in range(1, int(sys.argv[1]) + 1):
    d = os.path.join(H, f"cal/s{k}")
    os.makedirs(d, exist_ok=True)
    subprocess.run([PY, "noask_gpu.py", "Qwen/Qwen3-8B", "data", d, "--check", f"--seed={k}"],
                   cwd=H, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run([PY, "noask_ana.py", d, "data/human_v2", d + "/r.json"], cwd=H, check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    R = json.load(open(d + "/r.json"))
    row = {c: (v["mean_r"], round(v["p_shuffled_layout"], 4), round(v["p_random_dirs"], 4)) for c, v in R["cells"].items()}
    row["inject_x1"] = (R["inject"]["x1"]["mean_r"], round(R["inject"]["x1"]["p_shuffled_layout"], 4))
    rows.append(row)
    print(k, json.dumps(row), flush=True)
json.dump(rows, open(os.path.join(H, "cal/calib.json"), "w"), indent=1)
print("DONE")
