"""The real no-training prediction for one held-out part, for the figure's panel a. Same rule as r7ana.py
section (2): leave-one-mirror-group-out ridge from the 16 body-map numbers to the rest-pose 3-D position, alpha by inner
leave-one-group-out over the other groups; the part's predictions from its 8 test wordings, and their mean.
Also a front-view projection to the emBODY silhouette: col = a*y + b, row = c*z + d, fit by least squares on the parts that
have a silhouette position (round2_pos) under the same word.
python ridge_elbow.py MJX_DIR PART OUT_JSON [CODES]   (CODES relative to MJX_DIR; default the body map's codes_q8b.npz)"""
import json
import sys

import numpy as np

MJX, PART, OUT = sys.argv[1:4]
CODES = sys.argv[4] if len(sys.argv) > 4 else 'runs/codes/codes_q8b.npz'  # room arm: runs/codes_alt/codes_q8b_room.npz
sys.path.insert(0, MJX)
import folds as FO  # noqa: E402
import parts as PT  # noqa: E402

NAMES = list(PT.NAMES); NP = len(NAMES)
GRP = np.array([FO.group(n) for n in NAMES]); UG = sorted(set(GRP)); GI = np.array([UG.index(g) for g in GRP])
X = PT.rest_xyz().astype(np.float64)
cz = np.load(f'{MJX}/{CODES}'); assert list(cz['names']) == NAMES
z = cz['z'].astype(np.float64); NFIT = int(cz['nfit'])
ALPHAS = 10.0 ** np.arange(-3, 3.01, 0.5)


def fit(tr, a):
    Z = z[tr, :NFIT].reshape(-1, z.shape[-1]); Y = np.repeat(X[tr], NFIT, 0)
    mz, sz = Z.mean(0), Z.std(0) + 1e-9; Zs = (Z - mz) / sz; my = Y.mean(0)
    Wt = np.linalg.solve(Zs.T @ Zs + a * np.eye(Z.shape[1]), Zs.T @ (Y - my))
    return lambda Q: ((Q - mz) / sz) @ Wt + my


def logo(groups, a):
    e = []
    for g in groups:
        tr = [i for i in range(NP) if GI[i] in groups and GI[i] != g]
        f = fit(tr, a)
        e += [np.mean(np.log(np.linalg.norm(f(z[i, NFIT:]) - X[i], axis=1))) for i in range(NP) if GI[i] == g]
    return np.mean(e)


i = NAMES.index(PART); g = GI[i]
inner = [h for h in range(len(UG)) if h != g]
a = float(ALPHAS[int(np.argmin([logo(inner, a) for a in ALPHAS]))])
f = fit([j for j in range(NP) if GI[j] != g], a)
pred = f(z[i, NFIT:])
err = np.linalg.norm(pred - X[i], axis=1)
# front-view projection: torso frame x forward, y = the body's left, z up
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'map', 'emotion'))
import round2_pos as RP  # noqa: E402
pairs = {'head': 'head', 'chest': 'chest', 'navel': 'belly', 'left shoulder': ('shoulders', 1), 'right shoulder': ('shoulders', 0),
         'left elbow': ('elbows', 1), 'right elbow': ('elbows', 0), 'left wrist': ('wrists', 1), 'right wrist': ('wrists', 0),
         'left knee': ('knees', 1), 'right knee': ('knees', 0), 'left ankle': ('ankles', 1), 'right ankle': ('ankles', 0),
         'left toes': ('toes', 1), 'right toes': ('toes', 0), 'forehead': 'forehead', 'mouth': 'mouth'}
P3, P2 = [], []
for n, w in pairs.items():
    rc = RP.POS[w][0] if isinstance(w, str) else RP.POS[w[0]][w[1]]  # bilateral: index 1 = viewer's right = body's left
    P3.append(X[NAMES.index(n)]); P2.append(rc)
P3, P2 = np.array(P3), np.array(P2, float)
ac = np.polyfit(P3[:, 1], P2[:, 1], 1); ar = np.polyfit(P3[:, 2], P2[:, 0], 1)
proj = lambda p: [float(np.polyval(ar, p[..., 2])), float(np.polyval(ac, p[..., 1]))]  # (row, col)
resid = np.array([proj(p) for p in P3]) - P2
R = dict(part=PART, codes=CODES, fold_group=UG[g], alpha=a, true_xyz=X[i].tolist(), pred_xyz_mean=pred.mean(0).tolist(),
         pred_xyz_each_wording=pred.tolist(), err_cm_each=(100 * err).round(2).tolist(),
         err_cm_of_mean=round(float(100 * np.linalg.norm(pred.mean(0) - X[i])), 2),
         true_rc=proj(X[i]), pred_rc_mean=proj(pred.mean(0)), pred_rc_each=[proj(p) for p in pred],
         projection=dict(col_vs_y=ac.tolist(), row_vs_z=ar.tolist(), fit_rms_px=round(float(np.sqrt((resid ** 2).mean())), 1),
                         n_anchor_parts=len(P2)))
json.dump(R, open(OUT, 'w'), indent=1)
print(json.dumps({k: v for k, v in R.items() if k not in ('pred_xyz_each_wording', 'pred_rc_each')}, indent=1))
