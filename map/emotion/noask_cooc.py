"""Word co-occurrence baseline for the no-question body map. CPU.
python noask_cooc.py CORPUS_DIR HUMAN_DIR OUT_JSON
Corpus: WikiText-103 (raw, train split; Salesforce/wikitext on Hugging Face, the two train parquet files in CORPUS_DIR).
Unit: sentence (split on . ! ?). Emotion terms: the noun and adjective forms prompts.py uses for the states (NOUN, ADJ;
"a neutral state" -> neutral), whole words, lowercase. Body terms: prompts.PARTS singular + plural word for every part with
a region; a sentence counts for a region if it has any of that region's words.
Map: PMI(e, r) = log[(n(e, r) + 1) / (n(e) + 1)] - log[(n(r) + 1) / (N + 1)]. Then the same statistic as the Qwen maps:
per emotion, Pearson r over the 11 regions after removing each region's mean over the 13 emotions, against the human maps;
mean over emotions. Null: emotion labels permuted among the 13 emotions (10,000), since a text count has no body layout."""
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
E = PR.EMOTIONS; iN = E.index("neutral"); REG = PR.REGIONS; nR = len(REG)
IDXN = [k for k in range(len(E)) if k != iN]
EW = {e: {PR.NOUN[e].replace("a neutral state", "neutral"), PR.ADJ[e].replace("in love", "love")} for e in E}
RW = {r: set() for r in REG}
for s, p, r in PR.PARTS:
    if r is not None:
        RW[r] |= {s, p}
files = sorted(glob.glob(os.path.join(CD, "train-*.parquet")))
assert len(files) == 2, files
ne = np.zeros(len(E)); nr = np.zeros(nR); ner = np.zeros((len(E), nR)); N = 0
split = re.compile(r"(?<=[.!?])\s+")
for f in files:
    for t in pq.read_table(f, columns=["text"]).column("text").to_pylist():
        for sent in split.split(t):
            w = set(re.findall(r"[a-z]+", sent.lower()))
            if not w:
                continue
            N += 1
            ev = np.array([bool(w & EW[e]) for e in E]); rv = np.array([bool(w & RW[r]) for r in REG])
            ne += ev; nr += rv
            if ev.any() and rv.any():
                ner += np.outer(ev, rv)
PMI = np.log((ner + 1) / (ne[:, None] + 1)) - np.log((nr[None] + 1) / (N + 1))
Hm = np.load(os.path.join(HD, "subj_regions.npz"))["reg"].astype(np.float64).mean(0)
Hc = Hm[IDXN] - Hm[IDXN].mean(0)


def rr(M, Hc_):
    Mc = M[IDXN] - M[IDXN].mean(0)
    a = Mc - Mc.mean(1, keepdims=True); b = Hc_ - Hc_.mean(1, keepdims=True)
    return (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1))


r0 = rr(PMI, Hc)
rng = np.random.default_rng(0)
null = np.array([rr(PMI, Hc[rng.permutation(len(IDXN))]).mean() for _ in range(10000)])
R = dict(corpus="WikiText-103 raw train", sentences=N, emotion_words={e: sorted(EW[e]) for e in E},
         emotion_sentences={e: int(ne[k]) for k, e in enumerate(E)}, region_sentences={r: int(nr[i]) for i, r in enumerate(REG)},
         mean_r=round(float(r0.mean()), 4), p_label_perm=float((1 + (null >= r0.mean()).sum()) / 10001),
         per_emotion={E[k]: round(float(r0[i]), 3) for i, k in enumerate(IDXN)}, pmi=PMI.round(3).tolist())
json.dump(R, open(OUT, "w"), indent=1)
print(json.dumps({k: v for k, v in R.items() if k != "pmi"}, indent=1))
