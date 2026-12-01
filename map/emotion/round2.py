"""Round 2: continuous, neutral-referenced inside map; Qwen's own reliability and similarity structure;
then humans as one panel with a permuted-label null. CPU.
python round2.py STATES_DIR MAP_NPZ HUMAN_DIR WORDS_NPZ NORMS_CSV EMBSIM_JSON OUT_DIR

INSIDE MAP (fixed before looking at any result):
 1. Body map at layer L (mapfit rule): C_p = mean over mapfit's 24 fit wordings of the final-token state for each of the 17
    map places; mu = mean_p C_p; U = top-16 right singular vectors of C - mu; s = RMS of the 17 codes. At L = 30 this is
    map_body_8b (checked). z(h) = U^T (h - mu) / s.
 2. Place codes for the 43 parts: z_j = mean over the 24 fit wordings of z(place prompt).
 3. Code field on the emBODY silhouette: every front part gets its 2D silhouette position(s) (POS below; bilateral parts at
    both sides; back/spine/skin/muscles/bones have none). c(x) = sum_j K(x, pos_j) z_j / sum_j K, Gaussian K with sd 20 px,
    then centred over body pixels (removes the field's mean = the map centre).
 4. State: residual after layer L at the last prompt token (" my"), 14 emotions x 20 setups x 5 'most' answer prefixes.
    zbar_e = mean of z over those 100 prompts.
 5. Map_e(x) = c(x) . (zbar_e - zbar_neutral)   [PRIMARY, emBODY-style against neutral; neutral's own map is 0]
    variant: c(x) . (zbar_e - mean over the 14 emotions).
 Region value = mean of Map_e over the region's body pixels (11 regions, human_build.py label image).
RELIABILITY (Qwen's own): split-half over the 20 setups (10/10, all 5 prefixes in each half), 200 splits; bootstrap CI by
 resampling setups (300 x 20 splits); Spearman-Brown corrected value too. Across the 5 prefixes (each prefix's own map, all
 20 setups): mean pairwise r. Across layers: map at L vs L30, each layer with its own refit map. 'raw' = mean over emotions of
 r(A_e, B_e); 'specific' = same after removing each pixel/region's mean over emotions. Same numbers for the words map.
SIMILARITY STRUCTURE: Qwen's 14x14 map similarity (specific, mean-baseline maps, pixel level) vs (a) Warriner 2013
 valence/arousal/dominance distances, (b) Qwen's input-embedding cosine of the emotion nouns, (c) humans' map similarity,
 (d) Qwen's words-map similarity. Spearman over the 91 pairs; Mantel p from 10,000 emotion-label permutations.
HUMANS: per-emotion r (raw, specific) vs human region maps and pixel maps; null = permuted emotion labels (10,000).
"""
import sys, os, json, csv, numpy as np
from scipy.stats import spearmanr
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prompts as PR
SD, MAP, HD, WRD, NORMS, EMB, OUT = sys.argv[1:8]; os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(0)
E = PR.EMOTIONS; nE = len(E); iN = E.index("neutral"); REG = PR.REGIONS; nR = len(REG)
meta = json.load(open(os.path.join(SD, "allstates_meta.json")))
pk = [k for k, _ in meta["prefixes"]]; MOST = [i for i, k in enumerate(pk) if k.startswith("most")]
PS = np.load(os.path.join(SD, "prompt_states_all.npy"), mmap_mode="r")   # [14, 7, 20, 37, d]
P17 = np.load(os.path.join(SD, "place17_states_all.npy"), mmap_mode="r")  # [17, 32, 37, d]
P43 = np.load(os.path.join(SD, "place43_states_all.npy"), mmap_mode="r")  # [43, 32, 37, d]
nS = PS.shape[2]; nLp = PS.shape[3]
mp = np.load(MAP); L0 = int(mp["L_map"])
rg = np.load(os.path.join(HD, "regions.npz")); lab, mask = rg["label"], rg["mask"]
H, W = mask.shape
# 2D silhouette positions (row y, col x) on the 522x171 emBODY body; front view, the person's left is the viewer's right.
POS = {"head": [(14, 85)], "forehead": [(30, 85)], "temples": [(36, 62), (36, 108)], "brain": [(20, 85)], "eyes": [(42, 73), (42, 97)],
       "face": [(48, 85)], "cheeks": [(54, 68), (54, 102)], "jaw": [(64, 72), (64, 98)], "mouth": [(60, 85)], "lips": [(60, 85)],
       "throat": [(80, 85)], "neck": [(84, 85)], "shoulders": [(100, 40), (100, 130)], "chest": [(130, 85)], "heart": [(135, 100)],
       "lungs": [(130, 65), (130, 105)], "ribs": [(165, 60), (165, 110)], "stomach": [(200, 85)], "belly": [(232, 85)],
       "gut": [(222, 85)], "abdomen": [(212, 85)], "hips": [(280, 46), (280, 124)], "pelvis": [(285, 85)], "groin": [(306, 85)],
       "arms": [(170, 20), (170, 150)], "elbows": [(205, 17), (205, 153)], "wrists": [(252, 14), (252, 156)],
       "hands": [(282, 16), (282, 154)], "palms": [(280, 16), (280, 154)], "fingers": [(298, 18), (298, 152)],
       "fists": [(284, 16), (284, 154)], "legs": [(400, 64), (400, 106)], "thighs": [(360, 62), (360, 108)],
       "knees": [(410, 64), (410, 106)], "calves": [(450, 68), (450, 102)], "ankles": [(478, 70), (478, 100)],
       "feet": [(496, 72), (496, 98)], "toes": [(512, 70), (512, 100)]}
parts = [p[0] for p in PR.PARTS]
for k, v in POS.items():
    for (y, x) in v: assert mask[y, x], (k, y, x)
loc = [j for j, p in enumerate(parts) if p in POS]
pts = np.array([yx for j in loc for yx in POS[parts[j]]], float); owner = np.array([j for j in loc for _ in POS[parts[j]]])
step = 3; yy, xx = np.mgrid[0:H:step, 0:W:step]; sub = mask[::step, ::step]
px = np.stack([yy[sub], xx[sub]], 1).astype(float)                       # body pixels (subsampled 3x)
labsub = lab[::step, ::step][sub]
Kw = np.exp(-((px[:, None] - pts[None]) ** 2).sum(-1) / (2 * 20.0 ** 2)); Kw /= Kw.sum(1, keepdims=True)  # [npix, npts]
regA = np.stack([(labsub == r) / max((labsub == r).sum(), 1) for r in range(nR)])           # [11, npix]


def bodymap(L):
    X = P17[:, :24, L].astype(np.float64).mean(1); mu = X.mean(0)
    U = np.linalg.svd(X - mu, full_matrices=False)[2][:16].T; z17 = (X - mu) @ U; s = float(np.sqrt((z17 ** 2).mean()))
    return mu, U, s
def codes(L, mu, U, s):
    zp = ((P43[:, :24, L].astype(np.float64) - mu) @ U / s).mean(1)        # [43, 16]
    field = Kw @ zp[owner]; return field - field.mean(0)                   # [npix, 16]
def zprompts(L, mu, U, s):
    return (PS[:, :, :, L].astype(np.float64) - mu) @ U / s                # [14, 7, 20, 16]
cache = {}
def layer(L):
    if L not in cache:
        mu, U, s = bodymap(L); cache[L] = (codes(L, mu, U, s), zprompts(L, mu, U, s))
    return cache[L]
# check: L0 refit == stored map (up to PC signs): compare the 17 codes' Gram matrices
mu, U, s = bodymap(L0); z17 = (P17[:, :24, L0].astype(np.float64).mean(1) - mu) @ U / s
chk = float(np.corrcoef((z17 @ z17.T).ravel(), (mp["zc"] @ mp["zc"].T).ravel())[0, 1])
print("map refit check (Gram corr vs stored zc):", round(chk, 6), flush=True); assert chk > 0.999

def maps_from(Z, field, base="neutral", sidx=None, pidx=MOST):
    """Z [14,7,20,16] -> pixel maps [14, npix]"""
    sidx = np.arange(nS) if sidx is None else sidx
    zb = Z[:, pidx][:, :, sidx].mean((1, 2))                               # [14, 16]
    D = zb - (zb[iN] if base == "neutral" else zb.mean(0))
    return D @ field.T
def corr(a, b):
    a = a - a.mean(); b = b - b.mean(); n = np.sqrt((a * a).sum() * (b * b).sum()); return float((a * b).sum() / n) if n > 0 else np.nan
def rel(A, B, idx):
    """raw and specific mean r across the emotions in idx"""
    raw = np.nanmean([corr(A[k], B[k]) for k in idx])
    Ac, Bc = A[idx] - A[idx].mean(0), B[idx] - B[idx].mean(0)
    return raw, float(np.nanmean([corr(Ac[i], Bc[i]) for i in range(len(idx))]))
IDXN = [k for k in range(nE) if k != iN]; IDXA = list(range(nE))
field30, Z30 = layer(L0)
R = {"check_gram_corr": chk, "n_setups": nS, "n_most_prefixes": len(MOST), "kernel_sd_px": 20}

# ---------- step 1: before/after ----------
natp = os.path.join(os.path.dirname(os.path.abspath(__file__)), "nat_v1", "native_maps.npz")
Mpix = {b: maps_from(Z30, field30, b) for b in ("neutral", "mean")}
Mreg = {b: Mpix[b] @ regA.T for b in Mpix}
peak = {b: {E[k]: REG[int(np.argmax(Mreg[b][k]))] for k in range(nE) if not (b == "neutral" and k == iN)} for b in Mreg}
# 'before' with the same continuous field but no baseline (raw zbar), to isolate the effect of the subtraction
zb = Z30[:, MOST].mean((1, 2)); Mraw = (zb @ field30.T) @ regA.T
peak["no_baseline"] = {E[k]: REG[int(np.argmax(Mraw[k]))] for k in range(nE)}
if os.path.exists(natp):
    nm = np.load(natp)["decode_raw_most"]; peak["before_nearest_part_decode"] = {E[k]: REG[int(np.argmax(nm[k]))] for k in range(nE)}
R["peak_region"] = peak
R["chest_share"] = {b: float(np.mean([v == "chest" for v in peak[b].values()])) for b in peak}

# ---------- step 2: reliability ----------
def split_rel(Z, field, base, idx, nsplit=200, sset=None, level="pix"):
    sset = np.arange(nS) if sset is None else sset; out = []
    for _ in range(nsplit):
        pr = rng.permutation(sset); a, b = pr[: len(pr) // 2], pr[len(pr) // 2:]
        A, B = maps_from(Z, field, base, a), maps_from(Z, field, base, b)
        if level == "reg": A, B = A @ regA.T, B @ regA.T
        out.append(rel(A, B, idx))
    return np.array(out)
sb = lambda r: 2 * r / (1 + r)
relR = {}
for base, idx in (("neutral", IDXN), ("mean", IDXA)):
    for level in ("pix", "reg"):
        v = split_rel(Z30, field30, base, idx, level=level)
        boots = []
        for _ in range(300):
            ss = rng.integers(0, nS, nS); boots.append(split_rel(Z30, field30, base, idx, nsplit=20, sset=ss, level=level).mean(0))
        boots = np.array(boots)
        relR[f"{base}_{level}"] = dict(raw=float(v[:, 0].mean()), specific=float(v[:, 1].mean()),
                                       raw_ci=np.percentile(boots[:, 0], [2.5, 97.5]).tolist(), specific_ci=np.percentile(boots[:, 1], [2.5, 97.5]).tolist(),
                                       raw_sb=float(sb(v[:, 0].mean())), specific_sb=float(sb(v[:, 1].mean())))
        print("SPLIT", base, level, json.dumps(relR[f"{base}_{level}"]), flush=True)
R["split_half_setups"] = relR
# across prefixes (wordings): each 'most' prefix's map from all 20 setups
pm = {i: maps_from(Z30, field30, "neutral", pidx=[i]) for i in MOST}
pw = [rel(pm[i], pm[j], IDXN) for a, i in enumerate(MOST) for j in MOST[a + 1:]]
pm_m = {i: maps_from(Z30, field30, "mean", pidx=[i]) for i in MOST}
pw_m = [rel(pm_m[i], pm_m[j], IDXA) for a, i in enumerate(MOST) for j in MOST[a + 1:]]
R["across_prefixes"] = dict(prefixes=[meta["prefixes"][i][1] for i in MOST], neutral_raw=float(np.mean([x[0] for x in pw])),
                            neutral_specific=float(np.mean([x[1] for x in pw])), mean_raw=float(np.mean([x[0] for x in pw_m])),
                            mean_specific=float(np.mean([x[1] for x in pw_m])), n_pairs=len(pw),
                            pairs_specific_neutral=[float(x[1]) for x in pw])
# stronger/weaker prefixes as another wording family: map of (stronger - weaker) relative to neutral, vs the 'most' map
iS, iW = pk.index("stronger"), pk.index("weaker")
sw = maps_from(Z30, field30, "neutral", pidx=[iS]) - maps_from(Z30, field30, "neutral", pidx=[iW])
R["stronger_minus_weaker_vs_most"] = dict(zip(("raw", "specific"), rel(sw, Mpix["neutral"], IDXN)))
R["stronger_prefix_vs_most"] = dict(zip(("raw", "specific"), rel(maps_from(Z30, field30, "neutral", pidx=[iS]), Mpix["neutral"], IDXN)))
# across layers
lay = {}
for Lx in list(range(16, nLp, 2)) + [L0 - 1, L0 + 1]:
    f, Z = layer(Lx); Mx = maps_from(Z, f, "neutral")
    lay[Lx] = dict(zip(("raw_vs_L30", "specific_vs_L30"), rel(Mx, Mpix["neutral"], IDXN)))
    v = split_rel(Z, f, "neutral", IDXN, nsplit=50, level="pix"); lay[Lx]["split_half_specific"] = float(v[:, 1].mean())
    print("LAYER", Lx, json.dumps(lay[Lx]), flush=True)
R["across_layers"] = {int(k): v for k, v in sorted(lay.items())}
# words map reliability (stronger-minus-weaker log-odds, region level, split over the same 20 setups)
w = np.load(WRD); lp = w["logp"]; wk = list(w["kinds"]); nP = len(parts)
Areg = np.zeros((nR, nP))
for j, p in enumerate(PR.PARTS):
    if p[2] is not None: Areg[REG.index(p[2]), j] = 1
Areg /= Areg.sum(1, keepdims=True)
def wmap(sidx): return (lp[:, wk.index("stronger"), sidx] - lp[:, wk.index("weaker"), sidx]).mean(1)[:, :nP] @ Areg.T
wv = []
for _ in range(200):
    pr = rng.permutation(nS); wv.append(rel(wmap(pr[:10]), wmap(pr[10:]), IDXA))
wv = np.array(wv); wb = []
for _ in range(300):
    ss = rng.integers(0, nS, nS); t = []
    for _ in range(20):
        pr = rng.permutation(ss); t.append(rel(wmap(pr[:10]), wmap(pr[10:]), IDXA))
    wb.append(np.mean(t, 0))
wb = np.array(wb)
R["words_split_half_reg"] = dict(raw=float(wv[:, 0].mean()), specific=float(wv[:, 1].mean()), raw_ci=np.percentile(wb[:, 0], [2.5, 97.5]).tolist(),
                                 specific_ci=np.percentile(wb[:, 1], [2.5, 97.5]).tolist(), specific_sb=float(sb(wv[:, 1].mean())))
print("WORDS", json.dumps(R["words_split_half_reg"]), flush=True)
hs = np.load(os.path.join(HD, "subj_regions.npz"))["reg"].astype(np.float64); Hm = hs.mean(0)
hv = []
for _ in range(200):
    pr = rng.permutation(len(hs)); hv.append(rel(hs[pr[:len(hs) // 2]].mean(0), hs[pr[len(hs) // 2:]].mean(0), IDXA))
R["human_split_half_reg"] = dict(raw=float(np.mean([x[0] for x in hv])), specific=float(np.mean([x[1] for x in hv])), n_subjects=len(hs))

# ---------- similarity structure ----------
def spec_sim(M):
    Mc = M - M.mean(0); return np.array([[corr(Mc[a], Mc[b]) for b in range(nE)] for a in range(nE)])
iu = np.triu_indices(nE, 1)
Sq = spec_sim(Mpix["mean"])
norms = {r["Word"]: r for r in csv.DictReader(open(NORMS)) if r["Word"] in E}
V = np.array([[float(norms[e]["V.Mean.Sum"]), float(norms[e]["A.Mean.Sum"]), float(norms[e]["D.Mean.Sum"])] for e in E])
Vz = (V - V.mean(0)) / V.std(0)
sims = {"valence_arousal_dominance": -np.linalg.norm(Vz[:, None] - Vz[None], axis=-1), "valence": -np.abs(Vz[:, None, 0] - Vz[None, :, 0]),
        "arousal": -np.abs(Vz[:, None, 1] - Vz[None, :, 1]), "human_maps": spec_sim(Hm), "words_maps": spec_sim(wmap(np.arange(nS)))}
emb = json.load(open(EMB)); assert emb["emotions"] == E; sims["qwen_word_embedding"] = np.array(emb["cos"])
def mantel(A, B, n=10000):
    r0 = spearmanr(A[iu], B[iu])[0]; c = 0
    for _ in range(n):
        p = rng.permutation(nE); c += spearmanr(A[iu], B[p][:, p][iu])[0] >= r0
    return float(r0), float((c + 1) / (n + 1))
R["similarity_structure"] = {k: dict(zip(("spearman", "mantel_p"), mantel(Sq, v))) for k, v in sims.items()}
R["similarity_structure_words_maps"] = {k: dict(zip(("spearman", "mantel_p"), mantel(sims["words_maps"], v))) for k, v in sims.items() if k != "words_maps"}
R["similarity_structure_human_maps"] = {k: dict(zip(("spearman", "mantel_p"), mantel(sims["human_maps"], v))) for k, v in sims.items() if k != "human_maps"}
print("SIM inside", json.dumps(R["similarity_structure"]), flush=True)

# ---------- step 3: humans, permuted-label null ----------
px_h = np.load(os.path.join(HD, "pixel_stats.npz"))["mean"][::step, ::step][sub].T      # [14, npix]
def vs_human(Mp, Hp, idx):
    raw, spc = rel(Mp, Hp, idx); Mc, Hc = Mp[idx] - Mp[idx].mean(0), Hp[idx] - Hp[idx].mean(0)
    null = []
    for _ in range(10000):
        p = rng.permutation(len(idx)); null.append(np.mean([corr(Mc[i], Hc[p[i]]) for i in range(len(idx))]))
    null = np.array(null)
    per = {E[k]: corr(Mc[i], Hc[i]) for i, k in enumerate(idx)}
    return dict(raw=raw, specific=spc, perm_p=float((np.sum(null >= spc) + 1) / (len(null) + 1)), null_mean=float(null.mean()),
                null_95=float(np.percentile(null, 95)), per_emotion_specific=per)
R["vs_human"] = {"inside_pixel_neutral": vs_human(Mpix["neutral"], px_h, IDXN), "inside_region_neutral": vs_human(Mreg["neutral"], Hm, IDXN),
                 "inside_pixel_mean": vs_human(Mpix["mean"], px_h, IDXA), "words_region": vs_human(wmap(np.arange(nS)), Hm, IDXA)}
R["inside_vs_words_region"] = dict(zip(("raw", "specific"), rel(Mreg["mean"], wmap(np.arange(nS)), IDXA)))
print("HUMAN", json.dumps({k: {a: b for a, b in v.items() if a != "per_emotion_specific"} for k, v in R["vs_human"].items()}), flush=True)

json.dump(R, open(os.path.join(OUT, "round2_results.json"), "w"), indent=1)
# maps for the figure: full-resolution pixel maps (nearest upsample of the 3x grid is left to the figure); region tables
np.savez(os.path.join(OUT, "round2_maps.npz"), emotions=np.array(E), regions=np.array(REG), step=step, pix_yx=px.astype(np.int16),
         inside_pix_neutral=Mpix["neutral"], inside_pix_mean=Mpix["mean"], inside_reg_neutral=Mreg["neutral"], inside_reg_mean=Mreg["mean"],
         inside_reg_nobaseline=Mraw, human_pix_mean=px_h, human_reg_mean=Hm, words_reg_sw=wmap(np.arange(nS)),
         part_pos_y=np.array([p[0] for p in pts]), part_pos_x=np.array([p[1] for p in pts]), part_pos_name=np.array([parts[j] for j in owner]),
         sim_inside=Sq, **{"sim_" + k: v for k, v in sims.items()})
print("DONE", flush=True)
