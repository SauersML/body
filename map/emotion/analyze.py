"""Numbers for the body map of emotions (CPU).
python analyze.py PROBE_OUT HUMAN_OUT MAP_NPZ OUT_DIR

Words (Qwen's words; words.npz from probe.py):
  logp[e, kind, setup, cand] = log P(" cand" | chat prompt + prefix), summed over the candidate's tokens.
  W_sw[e, part]   = mean over setups of (logp[stronger] - logp[weaker])      PRIMARY words map (signed, like Nummenmaa's
                    activation minus deactivation); region value = mean over the region's parts.
  W_pmi[e, part]  = mean over setups of log softmax_cands(logp[most]) minus its mean over the 14 emotions (secondary);
  W_prob[e, part] = mean over setups of softmax_cands(logp[most]); region value = summed probability (descriptive).
Inside (Qwen inside; place_states.npy + story_states.npz from probe.py), layer L_map of map_body_8b (30 of 36):
  place direction  p_part = mean over the 24 mapfit 'fit' wordings of h_L(final token) - mu_map  (mu_map = the stored map's
                   centre = mean of the 17 original place centroids).
  emotion direction PRIMARY: d_e = mean_stories(e) h_L(mean over story tokens) - mean over the 12 neutral-state stories;
                   for 'neutral' itself: neutral-state stories - 24 mundane baseline stories.
  I[e, part] = cos(d_e, p_part); region value = mean over the region's parts.
  Variants also saved: pooling final / mean / readout (story + "\\nI feel it on my", final token) x baseline neutral / grand
  mean of the 14 states / mundane; and the cosine inside the map's 16-D subspace U.
Nulls:
  random-direction: 2000 isotropic Gaussian directions -> cos with each part direction (per-part null mean/sd -> z);
  label-shuffle: 1000 directions from 12 random emotion stories (any state) - 12 random others -> same;
  shuffled-part: for every correlation, 10000 random permutations of the 11 region labels of the model map -> p.
Human: per-subject region means of the world_emBODY maps (human_build.py), H[e, region] = mean over kept subjects.
Correlations per emotion across the 11 regions (Pearson r; Spearman too): words~human, inside~human, words~inside.
95% CIs by bootstrap (2000): words resample setups, inside resample stories (within each state), human resample subjects.
Also 14x14 'which human emotion map does each model map match best' and the pooled correlation over all 154 cells.
"""
import sys, os, json, numpy as np
from scipy.stats import spearmanr, rankdata
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prompts as PR

PO, HO, MAP, OUT = sys.argv[1:5]; os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(0); NB = 2000; NPERM = 10000
E = PR.EMOTIONS; nE = len(E); REG = PR.REGIONS; nR = len(REG)
parts = [p[0] for p in PR.PARTS]; nP = len(parts)
preg = [p[2] for p in PR.PARTS]
A = np.zeros((nR, nP))  # region <- parts averaging matrix
for j, r in enumerate(preg):
    if r is not None: A[REG.index(r), j] = 1
A /= A.sum(1, keepdims=True)

# ---------------- words ----------------
w = np.load(os.path.join(PO, "words.npz")); lp = w["logp"]; cands = list(w["cands"]); kinds = list(w["kinds"])
assert cands[:nP] == parts and list(w["emotions"]) == E
iM, iS, iW = kinds.index("most"), kinds.index("stronger"), kinds.index("weaker")
def words_maps(sidx):
    L = lp[:, :, sidx, :]  # [e, kind, s, cand]
    lsm = L[:, iM] - np.logaddexp.reduce(L[:, iM], axis=-1, keepdims=True)  # log softmax over all 48 candidates
    prob = np.exp(lsm).mean(1)[:, :nP]
    pmi = lsm.mean(1)[:, :nP]; pmi = pmi - pmi.mean(0, keepdims=True)
    sw = (L[:, iS] - L[:, iW]).mean(1)[:, :nP]
    return dict(sw=sw, pmi=pmi, prob=prob)
S = lp.shape[2]; Wp = words_maps(np.arange(S))
def to_reg(M, kind="mean"):
    return M @ A.T if kind == "mean" else M @ (A > 0).T.astype(float)

# sampled free replies: fraction of replies mentioning each region (any of its parts, singular or plural, word-boundary)
import re
SMP = None; sp = os.path.join(PO, "samples_big.jsonl")
if os.path.exists(sp):
    reps = [json.loads(l) for l in open(sp)]
    pat = {j: re.compile(r"\b(" + "|".join(sorted({PR.PARTS[j][0], PR.PARTS[j][1], PR.PARTS[j][1] + "s"}, key=len, reverse=True)) + r")\b", re.I)
           for j in range(nP)}
    Mpart = np.zeros((nE, nP)); Mreg = np.zeros((nE, nR)); cnt = np.zeros(nE)
    for r in reps:
        k = E.index(r["emotion"]); hit = np.array([bool(pat[j].search(r["reply"])) for j in range(nP)])
        Mpart[k] += hit; cnt[k] += 1
        for g in range(nR): Mreg[k, g] += hit[A[g] > 0].any()
    SMP = dict(parts=Mpart / cnt[:, None], regions=Mreg / cnt[:, None], n=cnt)

# ---------------- inside ----------------
mp = np.load(MAP); L = int(mp["L_map"]); mu = mp["mu"].astype(np.float64); U = mp["U"].astype(np.float64)
hp = np.load(os.path.join(PO, "place_states.npy"), mmap_mode="r")
Pd = hp[:, :24, L].astype(np.float64).mean(1) - mu                       # [43, d] place directions
Pn = Pd / np.linalg.norm(Pd, axis=1, keepdims=True)
PU = Pd @ U; PUn = PU / np.linalg.norm(PU, axis=1, keepdims=True)
st = np.load(os.path.join(PO, "story_states.npz")); keys = st["keys"]
POOL = {k: st[k][:, L].astype(np.float64) for k in ("mean", "final", "readout")}
idx = {e: np.flatnonzero(keys == e) for e in E + ["baseline"]}

def dirs(X, pick, base):
    """X [n, d]; pick: dict state -> story indices; base in {'neutral','grand','mundane'} -> [14, d]"""
    m = {e: X[pick[e]].mean(0) for e in E + ["baseline"]}
    D = []
    for e in E:
        if base == "neutral": b = m["baseline"] if e == "neutral" else m["neutral"]
        elif base == "grand": b = np.mean([m[x] for x in E], 0)
        else: b = m["baseline"]
        D.append(m[e] - b)
    return np.array(D)

def inside(D, sub=False):
    if sub:
        DU = D @ U; return (DU / np.linalg.norm(DU, axis=1, keepdims=True)) @ PUn.T
    return (D / np.linalg.norm(D, axis=1, keepdims=True)) @ Pn.T          # [14, 43]

variants = {}
for pool in POOL:
    for base in ("neutral", "grand", "mundane"):
        D = dirs(POOL[pool], idx, base)
        variants[f"{pool}_{base}"] = inside(D); variants[f"{pool}_{base}_U"] = inside(D, sub=True)
Ip = variants["mean_neutral"]

# nulls for the per-part cosines (primary pooling, full space)
d = Pd.shape[1]
G = rng.normal(size=(2000, d)); Ng = (G / np.linalg.norm(G, axis=1, keepdims=True)) @ Pn.T      # [2000, 43]
emo_idx = np.concatenate([idx[e] for e in E]); X = POOL["mean"]
Nl = []
for _ in range(1000):
    pr = rng.permutation(emo_idx); D = X[pr[:12]].mean(0) - X[pr[12:24]].mean(0); Nl.append(Pn @ (D / np.linalg.norm(D)))
Nl = np.array(Nl)
z_rand = (Ip - Ng.mean(0)) / Ng.std(0); z_lab = (Ip - Nl.mean(0)) / Nl.std(0)

# ---------------- human ----------------
hr = np.load(os.path.join(HO, "subj_regions.npz")); assert list(hr["emotions"]) == E and list(hr["regions"]) == REG
Hs = hr["reg"].astype(np.float64)  # [n_subj, 14, 11]
Hm = Hs.mean(0); Ht = Hm / (Hs.std(0, ddof=1) / np.sqrt(len(Hs)))

# ---------------- correlations ----------------
Wr, Ir = to_reg(Wp["sw"]), to_reg(Ip)
def corr(a, b): return float(np.corrcoef(a, b)[0, 1])
perms = np.array([rng.permutation(nR) for _ in range(NPERM)])
def perm_p(a, b):
    r0 = corr(a, b); rp = np.array([corr(a[p], b) for p in perms]); return float((np.sum(rp >= r0) + 1) / (NPERM + 1))

# bootstrap draws
bw, bi, bh = [], [], []
for _ in range(NB):
    bw.append(to_reg(words_maps(rng.integers(0, S, S))["sw"]))
    pick = {e: rng.choice(idx[e], len(idx[e])) for e in E + ["baseline"]}
    bi.append(to_reg(inside(dirs(POOL["mean"], pick, "neutral"))))
    bh.append(Hs[rng.integers(0, len(Hs), len(Hs))].mean(0))
bw, bi, bh = map(np.array, (bw, bi, bh))

pairs = {"words_vs_human": (Wr, Hm, bw, bh), "inside_vs_human": (Ir, Hm, bi, bh), "words_vs_inside": (Wr, Ir, bw, bi)}
rows = []
for name, (a, b, ba, bb) in pairs.items():
    for k, e in enumerate(E):
        bs = np.array([corr(ba[i, k], bb[i, k]) for i in range(NB)])
        rows.append(dict(pair=name, emotion=e, r=corr(a[k], b[k]), lo=float(np.nanpercentile(bs, 2.5)), hi=float(np.nanpercentile(bs, 97.5)),
                         spearman=float(spearmanr(a[k], b[k])[0]), p_shuffled_regions=perm_p(a[k], b[k])))
    # pooled over all cells, each map z-scored within emotion (pattern only) and raw
    za = (a - a.mean(1, keepdims=True)) / a.std(1, keepdims=True); zb = (b - b.mean(1, keepdims=True)) / b.std(1, keepdims=True)
    rows.append(dict(pair=name, emotion="ALL_pooled_raw", r=corr(a.ravel(), b.ravel())))
    rows.append(dict(pair=name, emotion="ALL_mean_of_14", r=float(np.mean([r["r"] for r in rows if r["pair"] == name and r["emotion"] in E])),
                     lo=float(np.nanpercentile([np.mean([corr(ba[i, k], bb[i, k]) for k in range(nE)]) for i in range(0, NB, 4)], 2.5)),
                     hi=float(np.nanpercentile([np.mean([corr(ba[i, k], bb[i, k]) for k in range(nE)]) for i in range(0, NB, 4)], 97.5))))
    # emotion identification: model map k vs every human map j
    C = np.array([[corr(a[k], b[j]) for j in range(nE)] for k in range(nE)])
    np.save(os.path.join(OUT, f"confusion_{name}.npy"), C)
    rows.append(dict(pair=name, emotion="ID_accuracy_top1", r=float(np.mean(C.argmax(1) == np.arange(nE))), chance=1 / nE))

# variants table: mean-of-14 correlation with human for every inside variant and words measure (robustness, not selection)
var_rows = []
for k, V in variants.items():
    R = to_reg(V); var_rows.append(dict(map="inside_" + k, mean_r_vs_human=float(np.mean([corr(R[i], Hm[i]) for i in range(nE)]))))
for k in ("sw", "pmi"):
    R = to_reg(Wp[k]); var_rows.append(dict(map="words_" + k, mean_r_vs_human=float(np.mean([corr(R[i], Hm[i]) for i in range(nE)]))))
if SMP is not None:
    R = SMP["regions"]; var_rows.append(dict(map="words_samples_mention_rate", mean_r_vs_human=float(np.nanmean([corr(R[i], Hm[i]) for i in range(nE)])),
                                             per_emotion={e: corr(R[i], Hm[i]) for i, e in enumerate(E)},
                                             vs_inside_mean_r=float(np.nanmean([corr(R[i], Ir[i]) for i in range(nE)]))))
R = to_reg(Wp["prob"], "sum"); var_rows.append(dict(map="words_prob_sum", mean_r_vs_human=float(np.mean([corr(R[i], Hm[i]) for i in range(nE)]))))
# layer sweep of the primary inside map (robustness only; L_map was fixed by the body-map line, not chosen here)
for Lx in range(4, hp.shape[2], 2):
    Pdx = hp[:, :24, Lx].astype(np.float64).mean(1); Pdx = Pdx - Pdx.mean(0)   # no stored map centre at other layers
    Dx = dirs(st["mean"][:, Lx].astype(np.float64), idx, "neutral")
    Ix = (Dx / np.linalg.norm(Dx, axis=1, keepdims=True)) @ (Pdx / np.linalg.norm(Pdx, axis=1, keepdims=True)).T
    R = to_reg(Ix); var_rows.append(dict(map=f"inside_mean_neutral_layer{Lx}_centre43", mean_r_vs_human=float(np.mean([corr(R[i], Hm[i]) for i in range(nE)]))))

# shared vs emotion-specific pattern, for every map: (a) mean over emotions of r(model_e, human_e);
# (b) same after removing each region's mean over the 14 emotions from both maps (emotion-specific part only);
# (c) r of the 14-emotion average maps (the shared part); (d) top-1 identification among 14 human maps on the specific part.
def spec(M):
    Mc, Hc = M - M.mean(0), Hm - Hm.mean(0)
    C = np.array([[corr(Mc[k], Hc[j]) for j in range(nE)] for k in range(nE)])
    return dict(mean_r=float(np.nanmean([corr(M[k], Hm[k]) for k in range(nE)])), specific_mean_r=float(np.nanmean(np.diag(C))),
                shared_r=corr(M.mean(0), Hm.mean(0)), specific_id_top1=float(np.mean(np.nanargmax(np.nan_to_num(C, nan=-9), 1) == np.arange(nE))))
spec_rows = {"words_sw": spec(Wr), "words_pmi": spec(to_reg(Wp["pmi"])), "words_prob_sum": spec(to_reg(Wp["prob"], "sum"))}
if SMP is not None: spec_rows["words_samples_mention_rate"] = spec(SMP["regions"])
for k, V in variants.items(): spec_rows["inside_" + k] = spec(to_reg(V))
# human ceiling: split-half (random halves of subjects, 200 splits)
sh = []
for _ in range(200):
    pr = rng.permutation(len(Hs)); a, b = Hs[pr[: len(Hs) // 2]].mean(0), Hs[pr[len(Hs) // 2:]].mean(0)
    ac, bc = a - a.mean(0), b - b.mean(0)
    sh.append((np.mean([corr(a[k], b[k]) for k in range(nE)]), np.mean([corr(ac[k], bc[k]) for k in range(nE)])))
sh = np.array(sh); spec_rows["HUMAN_split_half"] = dict(mean_r=float(sh[:, 0].mean()), specific_mean_r=float(sh[:, 1].mean()))
def spec_b(Mb, Hb):
    Mc, Hc = Mb - Mb.mean(0), Hb - Hb.mean(0); return np.mean([corr(Mc[k], Hc[k]) for k in range(nE)])
for name, Bm in (("words_sw", bw), ("inside_mean_neutral", bi)):
    v = np.array([spec_b(Bm[i], bh[i]) for i in range(0, NB, 2)])
    spec_rows[name]["specific_mean_r_ci"] = [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
    # permutation p for top-1 ID on the specific part: shuffle which human emotion each model map is paired with
    Mc, Hc = (to_reg(Wp["sw"]) if name == "words_sw" else Ir), Hm
    Mc, Hc = Mc - Mc.mean(0), Hc - Hc.mean(0); C = np.array([[corr(Mc[k], Hc[j]) for j in range(nE)] for k in range(nE)])
    acc0 = np.mean(C.argmax(1) == np.arange(nE)); pa = np.array([np.mean(C[:, p].argmax(1) == np.arange(nE)) for p in (rng.permutation(nE) for _ in range(5000))])
    spec_rows[name]["specific_id_p"] = float((np.sum(pa >= acc0) + 1) / 5001)
json.dump(spec_rows, open(os.path.join(OUT, "shared_vs_specific.json"), "w"), indent=1)
for k, v in spec_rows.items(): print("SPEC", k, json.dumps(v))
print("HUMAN subjects", len(Hs), "fully unpainted subjects", int((hr["untouched"] >= 0.9999).sum()))

# ---------------- write ----------------
def ci(B, k): return np.percentile(B, [2.5, 97.5], axis=0)
lo_w, hi_w = ci(bw, 0); lo_i, hi_i = ci(bi, 0); lo_h, hi_h = ci(bh, 0)
import csv
with open(os.path.join(OUT, "regions_table.csv"), "w", newline="") as f:
    cw = csv.writer(f); cw.writerow(["emotion", "region", "human_mean", "human_lo", "human_hi", "human_t", "words_sw", "words_lo", "words_hi",
                                     "words_prob_sum", "words_pmi", "inside_cos", "inside_lo", "inside_hi"])
    Wprob, Wpmi = to_reg(Wp["prob"], "sum"), to_reg(Wp["pmi"])
    for k, e in enumerate(E):
        for r, g in enumerate(REG):
            cw.writerow([e, g, Hm[k, r], lo_h[k, r], hi_h[k, r], Ht[k, r], Wr[k, r], lo_w[k, r], hi_w[k, r], Wprob[k, r], Wpmi[k, r], Ir[k, r], lo_i[k, r], hi_i[k, r]])
with open(os.path.join(OUT, "parts_table.csv"), "w", newline="") as f:
    cw = csv.writer(f); cw.writerow(["emotion", "part", "region", "words_sw", "words_pmi", "words_prob", "inside_cos", "inside_z_randdir", "inside_z_labelshuffle",
                                     "null_randdir_mean", "null_randdir_sd", "null_label_mean", "null_label_sd"])
    for k, e in enumerate(E):
        for j, p in enumerate(parts):
            cw.writerow([e, p, preg[j], Wp["sw"][k, j], Wp["pmi"][k, j], Wp["prob"][k, j], Ip[k, j], z_rand[k, j], z_lab[k, j],
                         Ng.mean(0)[j], Ng.std(0)[j], Nl.mean(0)[j], Nl.std(0)[j]])
with open(os.path.join(OUT, "correlations.csv"), "w", newline="") as f:
    keys_ = ["pair", "emotion", "r", "lo", "hi", "spearman", "p_shuffled_regions", "chance"]
    cw = csv.DictWriter(f, fieldnames=keys_); cw.writeheader(); [cw.writerow(r) for r in rows]
json.dump(var_rows, open(os.path.join(OUT, "variants_vs_human.json"), "w"), indent=1)
np.savez(os.path.join(OUT, "maps.npz"), emotions=np.array(E), regions=np.array(REG), parts=np.array(parts), part_region=np.array([str(r) for r in preg]),
         human_mean=Hm, human_t=Ht, words_sw=Wr, inside=Ir, words_sw_parts=Wp["sw"], words_pmi_parts=Wp["pmi"], words_prob_parts=Wp["prob"],
         inside_parts=Ip, inside_z_randdir=z_rand, inside_z_label=z_lab, n_subjects=len(Hs), L_map=L,
         samples_mention_regions=(SMP["regions"] if SMP is not None else np.zeros(0)),
         samples_mention_parts=(SMP["parts"] if SMP is not None else np.zeros(0)),
         **{"inside_parts_" + k: v for k, v in variants.items()})
for r in rows:
    if r["emotion"] in ("ALL_mean_of_14", "ALL_pooled_raw", "ID_accuracy_top1") or True:
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}))
print(json.dumps(var_rows, indent=0))
