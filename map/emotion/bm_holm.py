"""Body map round 2, per-emotion p-values. CPU.
python bm_holm.py STATES_DIR HUMAN_DIR R2_MAPS_NPZ OUT_JSON
Pipeline = round2.py's primary inside map at layer 30 (mapfit-rule refit of the body map, 43 place codes from the 24 fit
wordings, Gaussian field sd 20 px over the 38 located parts' emBODY positions, neutral-referenced, 5 'most' prefixes x 20
setups). Statistic per emotion e: the emotion-specific match r_e = Pearson r over the 11 regions between Qwen's and the
humans' region maps after removing each region's mean over the 13 non-neutral emotions (round2.py 'specific').
Null: 10,000 shuffled layouts only: the 38 located parts' silhouette positions permuted among the parts (ctrl.py B),
everything else unchanged; every shuffle recomputes all 13 r_e. p_e = (1 + #{null r_e >= real r_e}) / 10,001, one-sided.
Holm over the 13 emotions (neutral is the reference state, so its map is identically 0 and it has no test).
Checks: the real region maps must equal round2_maps.npz inside_reg_neutral (r2_v1), and the mean r must equal .298."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import prompts as PR  # noqa: E402
import round2_pos as RP  # noqa: E402

SD, HD, R2, OUT = sys.argv[1:5]
NSH = 10000
rng = np.random.default_rng(20261130)
E = PR.EMOTIONS; nE = len(E); iN = E.index("neutral"); REG = PR.REGIONS; nR = len(REG); L = 30
IDXN = [k for k in range(nE) if k != iN]
meta = json.load(open(os.path.join(SD, "allstates_meta.json"))); pk = [k for k, _ in meta["prefixes"]]
MOST = [i for i, k in enumerate(pk) if k.startswith("most")]
PS = np.load(os.path.join(SD, "prompt_states_all.npy"), mmap_mode="r")[:, :, :, L][:, MOST].astype(np.float64)  # [14,5,20,d]
P17 = np.load(os.path.join(SD, "place17_states_all.npy"), mmap_mode="r")[:, :24, L].astype(np.float64).mean(1)
P43 = np.load(os.path.join(SD, "place43_states_all.npy"), mmap_mode="r")[:, :24, L].astype(np.float64)
rg = np.load(os.path.join(HD, "regions.npz")); lab, mask = rg["label"], rg["mask"]; H, W = mask.shape
Hm = np.load(os.path.join(HD, "subj_regions.npz"))["reg"].astype(np.float64).mean(0)  # [14, 11]
parts = [p[0] for p in PR.PARTS]; loc = [j for j, p in enumerate(parts) if p in RP.POS]; keys = [parts[j] for j in loc]
step = 3; yy, xx = np.mgrid[0:H:step, 0:W:step]; sub = mask[::step, ::step]; px = np.stack([yy[sub], xx[sub]], 1).astype(float)
labsub = lab[::step, ::step][sub]; regA = np.stack([(labsub == r) / max((labsub == r).sum(), 1) for r in range(nR)])
mu = P17.mean(0); U = np.linalg.svd(P17 - mu, full_matrices=False)[2][:16].T; s = float(np.sqrt((((P17 - mu) @ U) ** 2).mean()))
zp = ((P43 - mu) @ U / s).mean(1)                       # [43, 16]
zb = ((PS - mu) @ U / s).mean((1, 2))                   # [14, 16]
D = zb - zb[iN]
Hc = Hm[IDXN] - Hm[IDXN].mean(0)


def region_maps(posmap):
    pts = np.array([yx for j in loc for yx in posmap[parts[j]]], float); owner = np.array([j for j in loc for _ in posmap[parts[j]]])
    K = np.exp(-((px[:, None] - pts[None]) ** 2).sum(-1) / (2 * 20.0 ** 2)); K /= K.sum(1, keepdims=True)
    field = K @ zp[owner]; field -= field.mean(0)
    return (D @ field.T) @ regA.T                        # [14, 11]


def per_emotion_r(M):
    Mc = M[IDXN] - M[IDXN].mean(0)
    a = Mc - Mc.mean(1, keepdims=True); b = Hc - Hc.mean(1, keepdims=True)
    return (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1))


M0 = region_maps(RP.POS)
ref = np.load(R2)["inside_reg_neutral"]
chk = float(np.corrcoef(M0[IDXN].ravel(), ref[IDXN].ravel())[0, 1])
r0 = per_emotion_r(M0)
print("check vs r2_v1 maps corr", round(chk, 6), "mean r", round(float(r0.mean()), 4), flush=True)
assert chk > 0.999, chk
null = np.empty((NSH, len(IDXN)))
for k in range(NSH):
    perm = rng.permutation(len(keys))
    null[k] = per_emotion_r(region_maps({keys[i]: RP.POS[keys[perm[i]]] for i in range(len(keys))}))
p = (1 + (null >= r0).sum(0)) / (NSH + 1)
order = np.argsort(p); m = len(p); holm = np.empty(m); run = 0.0
for rank, i in enumerate(order):
    run = max(run, min(1.0, (m - rank) * p[i])); holm[i] = run
pm = (1 + (null.mean(1) >= r0.mean()).sum()) / (NSH + 1)
R = dict(n_shuffles=NSH, layer=L, check_corr_vs_r2_v1=chk, mean_r=float(r0.mean()), mean_r_p_shuffled=float(pm),
         holm_family=len(IDXN), per_emotion={E[k]: dict(r=round(float(r0[i]), 4), p=float(p[i]), p_holm=float(holm[i]),
                                                       null_mean=round(float(null[:, i].mean()), 4),
                                                       null_q95=round(float(np.percentile(null[:, i], 95)), 4))
                                              for i, k in enumerate(IDXN)})
np.savez(os.path.splitext(OUT)[0] + "_null.npz", null=null.astype(np.float32), real=r0, emotions=np.array([E[k] for k in IDXN]))
json.dump(R, open(OUT, "w"), indent=1)
print(json.dumps(R, indent=1))
