"""Bundle the no-question body-map numbers for figures into one small JSON. CPU.
python fig_data.py NOASK_DIR OUT_JSON   (NOASK_DIR = the noask folder holding out_v1/, cal/, cooc.json)"""
import json
import os
import sys

import numpy as np

D, OUT = sys.argv[1:3]
R = json.load(open(os.path.join(D, "out_v1/noask_results.json")))
Z = np.load(os.path.join(D, "out_v1/primary_nulls.npz"))
C = json.load(open(os.path.join(D, "cooc.json")))
CAL = json.load(open(os.path.join(D, "cal/calib.json")))
emo = [str(e) for e in Z["emotions"]]
P = R["primary"]
assert [round(float(x), 3) for x in Z["real_r"]] == [P["per_emotion"][e] for e in emo]
L = Z["layout_null_per_emotion"]
q = lambda a, p: [round(float(v), 4) for v in np.percentile(a, p, axis=0)]
out = {
    "_fields": {
        "emotions": "order of all per-emotion lists (13; neutral is the reference, not plotted)",
        "unasked_r": "per-emotion Pearson r over 11 body regions, Qwen3-8B unasked map vs human emBODY map (both centred on each region's mean over the 13 emotions). Story with no emotion or body word, mean over story tokens, layer 30, minus neutral stories, projected onto the layer-30 body map",
        "unasked_mean_r": "mean of unasked_r (the tested statistic)",
        "p_*": "one-sided p of unasked_mean_r: shuffled body layout (10,000), emotion labels permuted (10,000), random same-norm directions (2,000)",
        "layout_null_per_emotion_q": "per-emotion r under 10,000 shuffled body layouts: 2.5, 50, 97.5 percentiles (the null band)",
        "layout_null_mean_q / label_null_mean_q": "same percentiles for the mean r under each null",
        "calibration_random_weight_seeds_L30": "12 random-weight Qwen3-shaped models through the same pipeline: [mean r, p layout, p random-dirs]; none p<.05, so the test is not too loose",
        "decode": "stories carry the emotion: 5-fold CV accuracy at layer 30",
        "cooc": "word co-occurrence baseline, WikiText-103 sentence PMI, same statistic; p = emotion-label permutation. lenient = all body words; strict = drops often-figurative words (head, face, temple, hand, palm, calf, heart), from featviz-a's cooc_robust_wt103.json",
        "no_CIs": "no bootstrap CIs were computed; the null bands are the uncertainty shown",
    },
    "emotions": emo,
    "unasked_r": [P["per_emotion"][e] for e in emo],
    "unasked_mean_r": P["mean_r"],
    "p_shuffled_layout": P["p_shuffled_layout"], "p_label_perm": P["p_label_perm"], "p_random_dirs": P["p_random_dirs"],
    "layout_null_per_emotion_q": {"2.5": q(L, 2.5), "50": q(L, 50), "97.5": q(L, 97.5)},
    "layout_null_mean_q": q(Z["layout_null_mean"], [2.5, 50, 97.5]),
    "label_null_mean_q": q(Z["label_null_mean"], [2.5, 50, 97.5]),
    "other_cells_mean_r": {k: v["mean_r"] for k, v in R["cells"].items()},
    "decode": R["decode"],
    "inject": {k: {"mean_r": v["mean_r"], "p_layout": v["p_shuffled_layout"], "p_label": v["p_label_perm"]} for k, v in R["inject"].items()},
    "calibration_random_weight_seeds_L30": [list(c["L30_mean"]) for c in CAL],
    "cooc": {"lenient": {"mean_r": C["mean_r"], "p": round(C["p_label_perm"], 4), "per_emotion": C["per_emotion"]},
             "strict": {"mean_r": 0.071, "p": 0.21}},
}
json.dump(out, open(OUT, "w"), indent=1)
print("ok", out["unasked_mean_r"], out["layout_null_mean_q"])
