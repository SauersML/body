"""No-question body map of emotions, CPU analysis of noask_gpu.py's states.
python noask_ana.py STATES_DIR HUMAN_DIR OUT_JSON
Same map and test as bm_holm.py (the published asked-version, mean r .298, p .003), with the emotion state replaced:
  map at layer L: the mapfit rule refit at L (17 places x 24 fit wordings; U = top-16 PCs; s = code RMS); 43 place codes;
  Gaussian field (sd 20 px) over the 38 located parts' emBODY positions, centred; region = mean over its pixels.
  emotion state (here): mean over the emotion's 20 stories of the story state, minus the same for the 20 neutral stories,
  projected into the map: D_e = U^T (hbar_e - hbar_neutral) / s.  Map_e = field . D_e.
  statistic: per emotion, Pearson r over the 11 regions after removing each region's mean over the 13 emotions, in both
  Qwen's and the humans' maps; mean over the 13 emotions.
  nulls: (a) shuffled layouts: the 38 located parts' positions permuted among the parts (10,000 for the primary cell,
  2,000 otherwise); (c) emotion labels permuted among the 13 emotions (10,000); (b) random directions: each emotion's difference replaced by a Gaussian vector of the same norm in the
  full 4096-d space (2,000 draws); one-sided p = (1 + #null >= real) / (n + 1).
PRIMARY (fixed before results): layer 30, mean-pooled stories. Also layers 28 and 32, and final-token pooling.
Decode check: 5-fold stratified CV over stories, logistic regression on layer-30 mean-pooled states (14 classes), and
nearest-direction (cosine to the training folds' class means minus the neutral mean; 13 emotion classes).
Injection check (inject.npz): D_e = mean over touch sentences of the layer-30 code change when the emotion direction is
added after layer 20; same statistic and layout null; random same-norm direction as control."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import prompts as PR  # noqa: E402
import round2_pos as RP  # noqa: E402

SD, HD, OUT = sys.argv[1:4]
meta = json.load(open(os.path.join(SD, "meta.json")))
LS = meta["layers"]
E = PR.EMOTIONS; nE = len(E); iN = E.index("neutral"); REG = PR.REGIONS; nR = len(REG)
IDXN = [k for k in range(nE) if k != iN]
SM = np.load(os.path.join(SD, "story_mean.npy")).astype(np.float64)    # [14, 20, nL, d]
SL = np.load(os.path.join(SD, "story_last.npy")).astype(np.float64)
P17 = np.load(os.path.join(SD, "place17.npy")).astype(np.float64)
P43 = np.load(os.path.join(SD, "place43.npy")).astype(np.float64)
rg = np.load(os.path.join(HD, "regions.npz")); lab, mask = rg["label"], rg["mask"]; H, W = mask.shape
Hm = np.load(os.path.join(HD, "subj_regions.npz"))["reg"].astype(np.float64).mean(0)  # [14, 11]
parts = [p[0] for p in PR.PARTS]; loc = [j for j, p in enumerate(parts) if p in RP.POS]; keys = [parts[j] for j in loc]
assert meta["places43"] == [p[1] for p in PR.PARTS]
step = 3; yy, xx = np.mgrid[0:H:step, 0:W:step]; sub = mask[::step, ::step]; px = np.stack([yy[sub], xx[sub]], 1).astype(float)
labsub = lab[::step, ::step][sub]; regA = np.stack([(labsub == r) / max((labsub == r).sum(), 1) for r in range(nR)])
Hc = Hm[IDXN] - Hm[IDXN].mean(0)
rng = np.random.default_rng(20261130)


def mapfit(iL):
    C = P17[:, :24, iL].mean(1); mu = C.mean(0)
    U = np.linalg.svd(C - mu, full_matrices=False)[2][:16].T
    s = float(np.sqrt((((C - mu) @ U) ** 2).mean()))
    zp = ((P43[:, :24, iL] - mu) @ U / s).mean(1)                       # [43, 16]
    return U, s, zp


def fields(zp, posmap):
    pts = np.array([yx for j in loc for yx in posmap[parts[j]]], float); owner = np.array([j for j in loc for _ in posmap[parts[j]]])
    K = np.exp(-((px[:, None] - pts[None]) ** 2).sum(-1) / (2 * 20.0 ** 2)); K /= K.sum(1, keepdims=True)
    f = K @ zp[owner]; f -= f.mean(0)
    return regA @ f                                                      # [11, 16]: region-mean field


def per_emotion_r(M):                                                    # M [14, 11]
    Mc = M[IDXN] - M[IDXN].mean(0)
    a = Mc - Mc.mean(1, keepdims=True); b = Hc - Hc.mean(1, keepdims=True)
    return (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1))


def test(D, zp, nsh):
    """D [14, 16] (neutral row 0): real per-emotion r, mean r, shuffled-layout p of the mean"""
    F0 = fields(zp, RP.POS)
    r0 = per_emotion_r(D @ F0.T)
    null = np.empty(nsh)
    for k in range(nsh):
        perm = rng.permutation(len(keys))
        null[k] = per_emotion_r(D @ fields(zp, {keys[i]: RP.POS[keys[perm[i]]] for i in range(len(keys))}).T).mean()
    return r0, float(r0.mean()), float((1 + (null >= r0.mean()).sum()) / (nsh + 1)), null


def label_null(D, zp, n):
    """emotion labels permuted among the 13 emotions (Qwen map rows shuffled against the human rows)"""
    M = D @ fields(zp, RP.POS).T
    r0 = per_emotion_r(M).mean(); out = np.empty(n); idx = np.array(IDXN)
    for k in range(n):
        Mp = M.copy(); Mp[idx] = M[idx[rng.permutation(len(idx))]]
        out[k] = per_emotion_r(Mp).mean()
    return float((1 + (out >= r0).sum()) / (n + 1))


def rand_null(dfull, U, s, F0, n):
    """random directions with each emotion's full-space norm"""
    out = np.empty(n)
    nrm = np.linalg.norm(dfull, axis=1)
    for k in range(n):
        g = rng.standard_normal(dfull.shape)
        g *= (nrm / np.maximum(np.linalg.norm(g, axis=1), 1e-12))[:, None]
        out[k] = per_emotion_r((g @ U / s) @ F0.T).mean()
    return out


R = dict(design=__doc__.split("\n")[2:16], layers=LS, map_check=meta["map_check"], cells={})
for pool, S in (("mean", SM), ("last", SL)):
    for L in (28, 30, 32):
        iL = LS.index(L)
        U, s, zp = mapfit(iL)
        hbar = S[:, :, iL].mean(1)                                       # [14, d]
        dfull = hbar - hbar[iN]
        D = dfull @ U / s
        primary = (pool == "mean" and L == 30)
        r0, mr, p_lay, nl = test(D, zp, 10000 if primary else 2000)
        F0 = fields(zp, RP.POS)
        rn = rand_null(dfull, U, s, F0, 2000)
        cell = dict(mean_r=round(mr, 4), p_shuffled_layout=p_lay, p_label_perm=label_null(D, zp, 10000), null_layout_mean=round(float(nl.mean()), 4),
                    p_random_dirs=float((1 + (rn >= mr).sum()) / (len(rn) + 1)), null_rand_mean=round(float(rn.mean()), 4),
                    per_emotion={E[k]: round(float(r0[i]), 3) for i, k in enumerate(IDXN)},
                    in_map_fraction=round(float(((dfull @ U) ** 2).sum() / (dfull ** 2).sum()), 4))
        R["cells"][f"L{L}_{pool}"] = cell
        print(f"L{L} {pool}: mean r {mr:.3f}  p_layout {p_lay:.4f}  p_rand {cell['p_random_dirs']:.4f}  p_label {cell['p_label_perm']:.4f}", flush=True)
R["primary"] = R["cells"]["L30_mean"]

# ---- decode: do the stories carry the emotion? (layer 30, mean-pooled) ----
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

i30 = LS.index(30)
X = SM[:, :, i30].reshape(14 * 20, -1); y = np.repeat(np.arange(14), 20)
skf = StratifiedKFold(5, shuffle=True, random_state=0)
acc_lr, acc_nd = [], []
for tr, te in skf.split(X, y):
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=3000)).fit(X[tr], y[tr])
    acc_lr.append((clf.predict(X[te]) == y[te]).mean())
    cm = np.stack([X[tr][y[tr] == c].mean(0) for c in range(14)]); dirs = cm - cm[iN]
    em = [c for c in range(14) if c != iN]; tm = np.isin(y[te], em)
    Xt = X[te][tm] - cm[iN]
    cos = (Xt @ dirs[em].T) / (np.linalg.norm(Xt, axis=1, keepdims=True) * np.linalg.norm(dirs[em], axis=1)[None])
    acc_nd.append((np.array(em)[cos.argmax(1)] == y[te][tm]).mean())
R["decode"] = dict(logreg_14class_cv_acc=round(float(np.mean(acc_lr)), 3), chance_14=round(1 / 14, 3),
                   nearest_direction_13class_cv_acc=round(float(np.mean(acc_nd)), 3), chance_13=round(1 / 13, 3))
print("decode", R["decode"], flush=True)

# ---- injection: emotion direction added at layer 20 while reading touch sentences; code change at layer 30 ----
inj = np.load(os.path.join(SD, "inject.npz"))
keys_i = [str(k) for k in inj["keys"]]
U, s, zp = mapfit(i30)
R["inject"] = {}
for tag in ("x1", "x4", "rand"):
    D = np.zeros((14, 16))
    for k in IDXN:
        D[k] = inj["dz"][keys_i.index(f"{E[k]}|{tag}")].mean(0)
    r0, mr, p_lay, nl = test(D, zp, 2000)
    R["inject"][tag] = dict(mean_r=round(mr, 4), p_shuffled_layout=p_lay, p_label_perm=label_null(D, zp, 10000), mean_abs_code_change=round(float(np.abs(D[IDXN]).mean()), 4),
                            per_emotion={E[k]: round(float(r0[i]), 3) for i, k in enumerate(IDXN)})
    print("inject", tag, R["inject"][tag]["mean_r"], p_lay, flush=True)
json.dump(R, open(OUT, "w"), indent=1)
print(json.dumps({k: v for k, v in R.items() if k != "design"}, indent=1))
