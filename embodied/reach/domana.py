"""Body map vs fixed-layout domains (city / key / chess; room for reference): the one results file (dom_results.json).
python domana.py MJX_DIR RUNS_DIR OUT_JSON      CPU; the bodyctl venv (mujoco, for rest_xyz).
Same tests as r7ana.py (body_vs_room_r7.json), with the sign turned so that the reported number is the ratio asked for:
d_part = log err(domain X) - log err(body), ratio = exp(mean over 53 parts of d) = geometric-mean error with X / with body;
ratio > 1 = the body map is better. 95% CI = exp(part-bootstrap CI of the mean, 10,000); p = two-sided sign flip over parts
(10,000); also one sign per mirror group, and the 36 parts outside the body map's 17 fit places.
(1) ridge: leave-one-mirror-group-out ridge, code -> 3-D rest position, alpha by inner LOGO (10^-3..10^3), train on the 24
    fit wordings, test on each held part's 8 test wordings; per part mean log error (m). Identical rule for every arm.
(2) controller: r7 folds f0-f4 x seeds 0, 1, arm runs f{f}_s{sd}_q8b_{X} paired with f{f}_s{sd}_q8b (common random
    numbers: identical held-out parts and start poses asserted per pair). Per episode log(max(final distance, 0.5 cm)),
    averaged per part; run-level exact flip over the run pairs."""
import itertools
import json
import os
import sys

import numpy as np

MJX, RUNS, OUT = sys.argv[1:4]
sys.path.insert(0, MJX)
import folds as FO  # noqa: E402
import parts as PT  # noqa: E402

NB = 10000
NAMES = list(PT.NAMES); NP = len(NAMES)
NEW = np.array([n not in PT.OLD17 for n in NAMES])
GRP = np.array([FO.group(n) for n in NAMES]); UG = sorted(set(GRP)); GI = np.array([UG.index(g) for g in GRP])
X = PT.rest_xyz().astype(np.float64)
ARMS = {'body': ('runs/codes', 'q8b'), 'room': ('runs/codes_alt', 'q8b_room'), 'city': ('runs/codes_dom', 'q8b_city'),
        'key': ('runs/codes_dom', 'q8b_key'), 'chess': ('runs/codes_dom', 'q8b_chess')}
CZ = {m: np.load(os.path.join(MJX, d, f'codes_{f}.npz')) for m, (d, f) in ARMS.items()}
for c in CZ.values():
    assert list(c['names']) == NAMES
NFIT = int(CZ['body']['nfit'])


def flip_test(d, seed, groups=None):
    r = np.random.default_rng(seed)
    s = r.choice([-1.0, 1.0], size=(NB, len(d) if groups is None else groups.max() + 1))
    if groups is not None:
        s = s[:, groups]
    return float((1 + (np.abs((s * d).mean(1)) >= abs(d.mean()) - 1e-15).sum()) / (NB + 1))


def boot(d, seed):
    b = d[np.random.default_rng(seed).integers(len(d), size=(NB, len(d)))].mean(1)
    return np.percentile(b, [2.5, 97.5])


def summarize(d, seed):
    d = np.asarray(d, float); lo, hi = boot(d, seed); nlo, nhi = boot(d[NEW], seed + 3)
    return dict(ratio=round(float(np.exp(d.mean())), 4), ratio_ci=[round(float(np.exp(lo)), 4), round(float(np.exp(hi)), 4)],
                mean_log_diff=round(float(d.mean()), 4), p_flip=flip_test(d, seed + 1), p_flip_mirror_groups=flip_test(d, seed + 2, GI),
                parts_body_better=int((d > 0).sum()), n_parts=len(d),
                new36=dict(ratio=round(float(np.exp(d[NEW].mean())), 4), ratio_ci=[round(float(np.exp(nlo)), 4), round(float(np.exp(nhi)), 4)],
                           p_flip=flip_test(d[NEW], seed + 4)),
                per_part={NAMES[i]: round(float(d[i]), 4) for i in range(len(d))})


def ridge_fit(Z, Y, a):
    mz, sz = Z.mean(0), Z.std(0) + 1e-9; Zs = (Z - mz) / sz; my = Y.mean(0)
    Wt = np.linalg.solve(Zs.T @ Zs + a * np.eye(Z.shape[1]), Zs.T @ (Y - my))
    return lambda Q: ((Q - mz) / sz) @ Wt + my


ALPHAS = 10.0 ** np.arange(-3, 3.01, 0.5)


def logo_err(z, train_g, alpha, test_groups):
    out = {}
    for g in test_groups:
        tr = [i for i in range(NP) if GI[i] in train_g and GI[i] != g]
        te = [i for i in range(NP) if GI[i] == g]
        f = ridge_fit(z[tr, :NFIT].reshape(-1, z.shape[-1]), np.repeat(X[tr], NFIT, 0), alpha)
        for i in te:
            out[i] = float(np.mean(np.log(np.linalg.norm(f(z[i, NFIT:]) - X[i], axis=1))))
    return out


R = dict(definition=__doc__.split('\n', 2)[2], ridge={}, controller={})
rid = {}
for m in ARMS:
    z = CZ[m]['z'].astype(np.float64); err = np.empty(NP)
    for g in range(len(UG)):
        inner = [h for h in range(len(UG)) if h != g]
        a = float(ALPHAS[int(np.argmin([np.mean(list(logo_err(z, inner, a, inner).values())) for a in ALPHAS]))])
        for i, v in logo_err(z, list(range(len(UG))), a, [g]).items():
            err[i] = v
    rid[m] = err
    R['ridge'][m] = dict(mean_log_err=round(float(err.mean()), 4), geomean_err_cm=round(float(100 * np.exp(err.mean())), 2))
for k, m in enumerate(a for a in ARMS if a != 'body'):
    R['ridge'][m]['vs_body'] = summarize(rid[m] - rid['body'], 100 + 10 * k)
base = np.array([np.log(np.linalg.norm(X[[j for j in range(NP) if GI[j] != GI[i]]].mean(0) - X[i])) for i in range(NP)])
R['ridge']['mean_position_only'] = dict(mean_log_err=round(float(base.mean()), 4), geomean_err_cm=round(float(100 * np.exp(base.mean())), 2))


def load(run):
    z = np.load(os.path.join(RUNS, run, 'eval_held.npz'))
    return z['part'], z['dist'][:, -1].astype(float), z['q0']


for k, m in enumerate(a for a in ARMS if a != 'body'):
    logd = {a: [[] for _ in range(NP)] for a in ('body', m)}; rs, w, pend = [], [], []
    for f in range(5):
        for sd in (0, 1):
            b, r = f'f{f}_s{sd}_q8b', f'f{f}_s{sd}_q8b_{m}'
            if not all(os.path.isfile(os.path.join(RUNS, x, 'final.json')) for x in (b, r)):
                pend.append(f'f{f}_s{sd}'); continue
            pb, fb, qb = load(b); pr, fr, qr = load(r)
            assert (pb == pr).all() and np.allclose(qb, qr), (b, r)
            assert sorted(set(NAMES[i] for i in pb)) == sorted(FO.FOLDS[f]), (f, b)
            lb, lr = np.log(np.maximum(fb, .005)), np.log(np.maximum(fr, .005)); us = np.unique(pb)
            rs.append(np.mean([lr[pb == u].mean() - lb[pb == u].mean() for u in us])); w.append(len(us))
            for u in us:
                logd['body'][u] += list(lb[pb == u]); logd[m][u] += list(lr[pb == u])
    c = dict(run_pairs=len(rs), pending=pend)
    if pend and rs:  # partial read while runs land: per finished run pair, exp(mean over its held parts of log X - log body)
        c['partial_ratio_by_run_pair'] = {k: round(float(np.exp(x)), 3) for k, x in zip([f'f{f}_s{sd}' for f in range(5) for sd in (0, 1) if f'f{f}_s{sd}' not in pend], rs)}
    if not pend:
        d = np.array([np.mean(logd[m][i]) - np.mean(logd['body'][i]) for i in range(NP)])
        c.update(vs_body=summarize(d, 200 + 10 * k), episodes_per_part=int(min(len(v) for v in logd['body'])))
        # each readout's own error, matching the ridge section: exp(mean over 53 parts of the part's mean log distance), in cm
        c['body_geomean_err_cm'] = round(float(100 * np.exp(np.mean([np.mean(logd['body'][i]) for i in range(NP)]))), 2)
        c[m + '_geomean_err_cm'] = round(float(100 * np.exp(np.mean([np.mean(logd[m][i]) for i in range(NP)]))), 2)
        rs, w = np.array(rs), np.array(w, float); obs = float((rs * w).sum() / w.sum())
        nulls = [float((np.array(s) * rs * w).sum() / w.sum()) for s in itertools.product([-1, 1], repeat=len(rs))]
        c['run_level_exact_p'] = float(np.mean(np.abs(nulls) >= abs(obs) - 1e-15))
        c['per_run_pair_mean_log_diff'] = [round(float(x), 4) for x in rs]
    R['controller'][m] = c
os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)
json.dump(R, open(OUT, 'w'), indent=1)
short = lambda v: {k: short(x) for k, x in v.items() if k != 'per_part'} if isinstance(v, dict) else v  # noqa: E731
print(json.dumps(short({k: v for k, v in R.items() if k != 'definition'}), indent=1))
