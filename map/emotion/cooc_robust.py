"""Robustness arms for noask_cooc.py (word co-occurrence baseline). CPU.
python cooc_robust.py CORPUS_DIR HUMAN_DIR OUT_JSON
Same corpus, emotion words, PMI, statistic and null (13-emotion label permutation, 10,000) as noask_cooc.py. Arms:
  sent_all     : sentence unit, all region words (should reproduce noask_cooc.py)
  sent_strict  : sentence unit, region words minus the ones often non-body in Wikipedia
                 (head, face, temple(s), hand(s), palm(s), calf, heart)
  win10_all    : +-10-word window around each emotion word (counts emotion-word occurrences; region present in window)
  win10_strict : window + strict words
Also reports, per arm, the region word counts and the leave-one-emotion-out stability (min/max mean r)."""
import glob
import json
import os
import re
import sys

import numpy as np
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import prompts as PR  # noqa: E402

CD, HD, OUT = sys.argv[1:4]
E = PR.EMOTIONS; iN = E.index("neutral"); REG = PR.REGIONS; nR = len(REG); nE = len(E)
IDXN = [k for k in range(nE) if k != iN]
EW = {e: {PR.NOUN[e].replace("a neutral state", "neutral"), PR.ADJ[e].replace("in love", "love")} for e in E}
DROP = {"head", "face", "temple", "temples", "hand", "hands", "palm", "palms", "calf", "heart"}
RW = {r: set() for r in REG}
for s, p, r in PR.PARTS:
    if r is not None:
        RW[r] |= {s, p}
RWS = {r: RW[r] - DROP for r in REG}
w2e = {w: k for k, e in enumerate(E) for w in EW[e]}
w2r = {w: i for i, r in enumerate(REG) for w in RW[r]}
w2rs = {w: i for i, r in enumerate(REG) for w in RWS[r]}
files = sorted(glob.glob(os.path.join(CD, "train-*.parquet")))
assert len(files) == 2, files
A = {a: dict(ne=np.zeros(nE), nr=np.zeros(nR), ner=np.zeros((nE, nR)), N=0) for a in ("sent_all", "sent_strict", "win10_all", "win10_strict")}
split = re.compile(r"(?<=[.!?])\s+"); tokre = re.compile(r"[a-z]+")
for f in files:
    for t in pq.read_table(f, columns=["text"]).column("text").to_pylist():
        for sent in split.split(t):
            toks = tokre.findall(sent.lower())
            if not toks:
                continue
            ev = np.zeros(nE, bool); ra = np.zeros(nR, bool); rs = np.zeros(nR, bool)
            epos, rpos, rspos = [], [], []
            for j, w in enumerate(toks):
                if w in w2e:
                    ev[w2e[w]] = True; epos.append((j, w2e[w]))
                if w in w2r:
                    ra[w2r[w]] = True; rpos.append((j, w2r[w]))
                if w in w2rs:
                    rs[w2rs[w]] = True; rspos.append((j, w2rs[w]))
            for a, rv in (("sent_all", ra), ("sent_strict", rs)):
                d = A[a]; d["N"] += 1; d["ne"] += ev; d["nr"] += rv
                if ev.any() and rv.any():
                    d["ner"] += np.outer(ev, rv)
            # window arms: unit = token position; N = tokens; n(e) = emotion-word occurrences; n(r) = region-word occurrences
            for a, rp in (("win10_all", rpos), ("win10_strict", rspos)):
                d = A[a]; d["N"] += len(toks)
                for _, i in rp:
                    d["nr"][i] += 1
                for j, k in epos:
                    d["ne"][k] += 1
                    hit = {i for (q, i) in rp if abs(q - j) <= 10}
                    for i in hit:
                        d["ner"][k, i] += 1
Hm = np.load(os.path.join(HD, "subj_regions.npz"))["reg"].astype(np.float64).mean(0)
Hc = Hm[IDXN] - Hm[IDXN].mean(0)


def rr(M, Hc_):
    Mc = M[IDXN] - M[IDXN].mean(0)
    a = Mc - Mc.mean(1, keepdims=True); b = Hc_ - Hc_.mean(1, keepdims=True)
    return (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1))


R = dict(corpus="WikiText-103 raw train", drop_words=sorted(DROP), arms={})
for a, d in A.items():
    win = a.startswith("win")
    # window PMI: P(r in window | e) vs P(r at a token) * 21 (window width) -- the constant cancels in the centred r
    PMI = np.log((d["ner"] + 1) / (d["ne"][:, None] + 1)) - np.log((d["nr"][None] + 1) / (d["N"] + 1))
    r0 = rr(PMI, Hc)
    rng = np.random.default_rng(0)
    null = np.array([rr(PMI, Hc[rng.permutation(len(IDXN))]).mean() for _ in range(10000)])
    loo = [float(np.delete(r0, i).mean()) for i in range(len(IDXN))]
    R["arms"][a] = dict(units=int(d["N"]), unit="token (window +-10)" if win else "sentence",
                        mean_r=round(float(r0.mean()), 4), p_label_perm=float((1 + (null >= r0.mean()).sum()) / 10001),
                        null_mean=round(float(null.mean()), 4), null_95=round(float(np.quantile(null, .95)), 4),
                        loo_min=round(min(loo), 4), loo_max=round(max(loo), 4),
                        per_emotion={E[k]: round(float(r0[i]), 3) for i, k in enumerate(IDXN)},
                        emotion_counts={e: int(d["ne"][k]) for k, e in enumerate(E)},
                        region_counts={r: int(d["nr"][i]) for i, r in enumerate(REG)},
                        pair_counts=d["ner"].astype(int).tolist(), pmi=PMI.round(3).tolist())
    print(a, R["arms"][a]["mean_r"], R["arms"][a]["p_label_perm"], flush=True)
json.dump(R, open(OUT, "w"), indent=1)
print("COOC_ROBUST_DONE", flush=True)
