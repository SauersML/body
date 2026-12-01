"""Body map vs room map: the one results file (body_vs_room_r7.json). CPU; needs the bodyctl venv (mujoco, for rest_xyz).
python r7ana.py MJX_DIR RUNS_DIR OUT_JSON
Both maps read the same 53 body-part sentences x 32 wordings at Qwen3-8B layer 30 through 16 directions (codes_q8b vs
codes_q8b_room, RMS matched; readout_alt.py). Physical position = the part's target at the rest pose (parts.rest_xyz).
Every test below is paired by part: d_part = body - room, negative = body map better.
Test (all sections): sign-flip permutation of the per-part differences (10,000 random flips, two-sided, statistic = mean
over parts) and a 95% CI by part bootstrap (10,000). Secondary checks: flips by mirror group (twins share one sign) and the
36 parts outside the body map's 17 fit places.
(1) layout: Spearman rho over all 1,378 part pairs between code distance and physical distance; code of a part = mean over
    all 32 wordings (the one definition; the first-24-only variant gave .566 vs .577 and is not used).
(2) no-training read: leave-one-mirror-group-out ridge from a part's 16-d code to its 3-D position. Train on the 24 fit
    wordings of the other 31 groups' parts; predict each of the held group's 8 test wordings; outcome per part = mean over
    its 8 wordings of log(prediction error in m). Ridge alpha by inner leave-one-group-out on the training groups (grid
    10^-3..10^3), the same rule for both maps; inputs z-scored on the training rows.
(3) controller: r7 rotating folds f0-f4 (every part held out once, twins together), seeds 0 and 1, body and room arms
    trained with identical folds, seeds, init, batches and start poses (common random numbers; checked per pair). Outcome
    per episode = log(max(final fingertip distance, 0.5 cm)), averaged per part over 64 eval poses x seeds. Also the
    fold-x-seed flip (the training run as the unit: exact over 2^(runs pairs))."""
import itertools
import json
import os
import sys

import numpy as np
from scipy.stats import rankdata

MJX, RUNS, OUT = sys.argv[1:4]
sys.path.insert(0, MJX)
import folds as FO  # noqa: E402
import parts as PT  # noqa: E402

NB = 10000
NAMES = list(PT.NAMES); NP = len(NAMES)
NEW = np.array([n not in PT.OLD17 for n in NAMES])
GRP = np.array([FO.group(n) for n in NAMES]); UG = sorted(set(GRP)); GI = np.array([UG.index(g) for g in GRP])
X = PT.rest_xyz().astype(np.float64)
CZ = {m: np.load(os.path.join(MJX, d, f'codes_{f}.npz')) for m, d, f in
      (('body', 'runs/codes', 'q8b'), ('room', 'runs/codes_alt', 'q8b_room'), ('rand', 'runs/codes_alt', 'q8b_rand'))}
for c in CZ.values():
    assert list(c['names']) == NAMES
NFIT = int(CZ['body']['nfit'])


def flip_test(d, seed, groups=None):
    """two-sided sign-flip p for mean(d) (random flips, NB); groups: one sign per group"""
    r = np.random.default_rng(seed)
    if groups is None:
        s = r.choice([-1.0, 1.0], size=(NB, len(d)))
        null = (s * d).mean(1)
    else:
        s = r.choice([-1.0, 1.0], size=(NB, groups.max() + 1))[:, groups]
        null = (s * d).mean(1)
    return float((1 + (np.abs(null) >= abs(d.mean()) - 1e-15).sum()) / (NB + 1))


def boot_ci(d, seed):
    r = np.random.default_rng(seed)
    b = d[r.integers(len(d), size=(NB, len(d)))].mean(1)
    return [round(float(np.percentile(b, 2.5)), 4), round(float(np.percentile(b, 97.5)), 4)]


def summarize(d, seed, tag=''):
    d = np.asarray(d, float)
    return dict(mean_diff=round(float(d.mean()), 4), ci=boot_ci(d, seed), p_flip=flip_test(d, seed + 1),
                p_flip_mirror_groups=flip_test(d, seed + 2, GI), parts_body_better=int((d < 0).sum()), n_parts=len(d),
                new36=dict(mean_diff=round(float(d[NEW].mean()), 4), ci=boot_ci(d[NEW], seed + 3), p_flip=flip_test(d[NEW], seed + 4)),
                per_part={NAMES[i]: round(float(d[i]), 4) for i in range(len(d))})


R = {}
# (1) layout
iu, ju = np.triu_indices(NP, 1)
phys = np.linalg.norm(X[iu] - X[ju], axis=1)


def spear(a, b):
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def rho(C):
    return spear(np.linalg.norm(C[iu] - C[ju], axis=1), phys)


lay = {}
for m, c in CZ.items():
    lay[m] = round(rho(c['z'].mean(1)), 4)
    lay[m + '_first24_not_used'] = round(rho(c['z'][:, :NFIT].mean(1)), 4)
# per-part layout contribution: rho over the 52 pairs touching each part (paired body - room)
pp = {}
for m in ('body', 'room'):
    C = CZ[m]['z'].mean(1)
    pp[m] = np.array([spear(np.linalg.norm(C[[j for j in range(NP) if j != i]] - C[i], axis=1),
                            np.linalg.norm(X[[j for j in range(NP) if j != i]] - X[i], axis=1)) for i in range(NP)])
lay['per_part_rho_body_minus_room'] = summarize(-(pp['body'] - pp['room']), 11)  # sign: negative = body better
lay['per_part_rho_body_minus_room']['note'] = 'stored as room - body rho so that negative = body better, like the other sections'
R['layout'] = lay


# (2) no-training ridge
def ridge_fit(Z, Y, a):
    mz, sz = Z.mean(0), Z.std(0) + 1e-9; Zs = (Z - mz) / sz; my = Y.mean(0)
    Wt = np.linalg.solve(Zs.T @ Zs + a * np.eye(Z.shape[1]), Zs.T @ (Y - my))
    return lambda Q: ((Q - mz) / sz) @ Wt + my


ALPHAS = 10.0 ** np.arange(-3, 3.01, 0.5)


def logo_err(z, train_g, alpha, test_groups):
    """mean log error over the test wordings of each part in test_groups, training on train_g minus that group"""
    out = {}
    for g in test_groups:
        tr = [i for i in range(NP) if GI[i] in train_g and GI[i] != g]
        te = [i for i in range(NP) if GI[i] == g]
        Z = z[tr, :NFIT].reshape(-1, z.shape[-1]); Y = np.repeat(X[tr], NFIT, 0)
        f = ridge_fit(Z, Y, alpha)
        for i in te:
            out[i] = float(np.mean(np.log(np.linalg.norm(f(z[i, NFIT:]) - X[i], axis=1))))
    return out


rid = {}
for m in ('body', 'room'):
    z = CZ[m]['z'].astype(np.float64); err = np.empty(NP); chosen = {}
    for g in range(len(UG)):
        inner = [h for h in range(len(UG)) if h != g]
        sc = [np.mean(list(logo_err(z, inner, a, inner).values())) for a in ALPHAS]
        a = float(ALPHAS[int(np.argmin(sc))]); chosen[UG[g]] = a
        for i, v in logo_err(z, list(range(len(UG))), a, [g]).items():
            err[i] = v
    rid[m] = err; R.setdefault('ridge', {})[m + '_mean_log_err'] = round(float(err.mean()), 4)
    R['ridge'][m + '_median_err_cm'] = round(float(100 * np.exp(np.median(err))), 2)
    R['ridge'][m + '_alpha_by_group'] = chosen
R['ridge']['test'] = summarize(rid['body'] - rid['room'], 21)
# no-information reference: predict the mean position of the training groups' parts
base = np.array([np.log(np.linalg.norm(X[[j for j in range(NP) if GI[j] != GI[i]]].mean(0) - X[i])) for i in range(NP)])
R['ridge']['mean_position_only_mean_log_err'] = round(float(base.mean()), 4)
R['ridge']['room_minus_mean_position'] = summarize(rid['room'] - base, 22)
R['ridge']['body_minus_mean_position'] = summarize(rid['body'] - base, 23)


# (3) controller
def load(arm):
    z = np.load(os.path.join(RUNS, arm, 'eval_held.npz'))
    return z['part'], z['dist'][:, -1].astype(float), z['q0']


ctl, logd, pairs, cm = {}, {m: [[] for _ in range(NP)] for m in ('body', 'room')}, [], {m: [[] for _ in range(NP)] for m in ('body', 'room')}
for f in range(5):
    for sd in (0, 1):
        b, r = f'f{f}_s{sd}_q8b', f'f{f}_s{sd}_q8b_room'
        if not all(os.path.isfile(os.path.join(RUNS, a, 'final.json')) for a in (b, r)):
            ctl.setdefault('pending', []).append(f'f{f}_s{sd}')
            continue
        pb, fb, qb = load(b); pr, fr, qr = load(r)
        assert (pb == pr).all() and np.allclose(qb, qr), (b, r)
        assert sorted(set(NAMES[i] for i in pb)) == sorted(FO.FOLDS[f]), (f, b)
        lb, lr = np.log(np.maximum(fb, .005)), np.log(np.maximum(fr, .005))
        pairs.append(np.array([[lb[pb == u].mean() - lr[pb == u].mean(), u] for u in np.unique(pb)]))
        for u in np.unique(pb):
            logd['body'][u] += list(lb[pb == u]); logd['room'][u] += list(lr[pb == u])
            cm['body'][u] += list(100 * fb[pb == u]); cm['room'][u] += list(100 * fr[pb == u])
have = np.array([len(logd['body'][i]) > 0 for i in range(NP)])
ctl['parts_with_data'] = int(have.sum()); ctl['run_pairs'] = len(pairs)
if have.all():
    d = np.array([np.mean(logd['body'][i]) - np.mean(logd['room'][i]) for i in range(NP)])
    ctl['test'] = summarize(d, 31)
    ctl['body_mean_cm'] = round(float(np.mean([np.mean(cm['body'][i]) for i in range(NP)])), 2)
    ctl['room_mean_cm'] = round(float(np.mean([np.mean(cm['room'][i]) for i in range(NP)])), 2)
    ctl['ratio_body_over_room_geomean'] = round(float(np.exp(d.mean())), 4)
    ctl['episodes_per_part'] = int(min(len(v) for v in logd['body']))
    # the training run as the unit: one sign per (fold, seed) run pair, exact
    rs = np.array([p[:, 0].mean() for p in pairs])
    w = np.array([len(p) for p in pairs], float)
    obs = float((rs * w).sum() / w.sum())
    nulls = [float((np.array(s) * rs * w).sum() / w.sum()) for s in itertools.product([-1, 1], repeat=len(rs))]
    ctl['run_level_exact_p'] = float(np.mean(np.abs(nulls) >= abs(obs) - 1e-15))
    ctl['per_run_pair_mean_diff'] = [round(float(x), 4) for x in rs]
R['controller'] = ctl
json.dump(R, open(OUT, 'w'), indent=1)
print(json.dumps({k: ({kk: vv for kk, vv in v.items() if kk not in ('per_part',)} if isinstance(v, dict) else v) for k, v in R.items()}, indent=1, default=str)[:6000])
