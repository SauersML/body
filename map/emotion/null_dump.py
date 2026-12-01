"""Save the primary cell's null distributions (layer 30, mean-pooled) for figures. CPU.
python null_dump.py STATES_DIR HUMAN_DIR OUT_NPZ
Runs noask_ana.py's own definitions (exec up to its cell loop), then: real per-emotion r; 10,000 shuffled-layout null mean r
and per-emotion r [10000, 13]; 10,000 emotion-label-permutation null mean r."""
import os
import sys

import numpy as np

H = os.path.dirname(os.path.abspath(__file__))
SD, HD, OUT = sys.argv[1:4]
src = open(os.path.join(H, "noask_ana.py")).read()
sys.argv = ["noask_ana.py", SD, HD, "/dev/null"]
g = {"__file__": os.path.join(H, "noask_ana.py"), "__name__": "noask_defs"}
exec(src[:src.index("R = dict(")], g)
rng = np.random.default_rng(7)
iL = g["LS"].index(30)
U, s, zp = g["mapfit"](iL)
hbar = g["SM"][:, :, iL].mean(1)
D = (hbar - hbar[g["iN"]]) @ U / s
F0 = g["fields"](zp, g["RP"].POS)
r0 = g["per_emotion_r"](D @ F0.T)
keys, POS = g["keys"], g["RP"].POS
lay = np.empty((10000, 13))
for k in range(10000):
    p = rng.permutation(len(keys))
    lay[k] = g["per_emotion_r"](D @ g["fields"](zp, {keys[i]: POS[keys[p[i]]] for i in range(len(keys))}).T)
M = D @ F0.T; idx = np.array(g["IDXN"]); lab = np.empty(10000)
for k in range(10000):
    Mp = M.copy(); Mp[idx] = M[idx[rng.permutation(len(idx))]]
    lab[k] = g["per_emotion_r"](Mp).mean()
emo = [g["E"][k] for k in g["IDXN"]]
np.savez(OUT, emotions=np.array(emo), real_r=r0, layout_null_per_emotion=lay, layout_null_mean=lay.mean(1), label_null_mean=lab)
print("real mean", round(float(r0.mean()), 4), "layout p", (1 + (lay.mean(1) >= r0.mean()).sum()) / 10001,
      "label p", (1 + (lab >= r0.mean()).sum()) / 10001, "layout 2.5/97.5", np.percentile(lay.mean(1), [2.5, 97.5]).round(3))
