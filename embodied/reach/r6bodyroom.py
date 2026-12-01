"""Body map vs room map, direct test. CPU only; needs the bodyctl venv (mujoco, for rest_xyz).
python r6bodyroom.py RUNS_DIR CODE_DIR OUT_JSON
(a) Layout: Spearman rho between code distance and physical distance over part pairs, for the body map (codes_q8b) and
    the room map (codes_q8b_room: the same 53 body-part sentences x 32 wordings read through 16 room-map directions, RMS
    matched), plus random directions (codes_q8b_rand). Code of a part = mean over its 32 wordings (16-d); physical = 3-d
    rest-pose position of the part's target (parts.rest_xyz). Pair sets: all pairs of the 53 parts; pairs touching a held
    part (10 held x 52 others, held = the r6 mc split, never trained). Paired bootstrap over parts (4000): resample parts
    with replacement, recompute both rhos on the same draw (pairs of a part with its own copy dropped) -> body - room CI.
(b) Reach: body - room final fingertip distance (cm) on the held parts, paired on identical episodes (same part, same
    start pose; checked), seed by seed (q8b_sK vs q8b_room_sK) and pooled over the seeds present. Per part: mean diff +
    episode-bootstrap CI; overall: two-level bootstrap (parts, then episodes within part); within-5/10 cm diffs too."""
import json
import os
import sys

import numpy as np
from scipy.stats import rankdata

RUNS, CODES, OUT = sys.argv[1:4]
sys.path.insert(0, CODES)
import parts as PT  # noqa: E402

NB = 4000
RNG = np.random.default_rng(0)
NAMES = list(PT.NAMES)
X = PT.rest_xyz()
HELD = sorted({NAMES[i] for i in np.load(os.path.join(RUNS, 'q8b', 'eval_held.npz'))['part']})
H = [NAMES.index(n) for n in HELD]


def spear(a, b):
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def pairs(idx, touch):
    """index pairs (i<j positions in idx) of distinct parts; touch: keep only pairs with a held part."""
    ii, jj = np.triu_indices(len(idx), 1)
    keep = idx[ii] != idx[jj]
    if touch:
        hs = np.isin(idx, H)
        keep &= hs[ii] | hs[jj]
    return idx[ii[keep]], idx[jj[keep]]


def rho(C, idx, touch):
    a, b = pairs(idx, touch)
    return spear(np.linalg.norm(C[a] - C[b], axis=1), np.linalg.norm(X[a] - X[b], axis=1))


maps = {m: np.load(os.path.join(CODES, d, f'codes_{f}.npz'))['z'].mean(1)
        for m, d, f in (('body', 'runs/codes', 'q8b'), ('room', 'runs/codes_alt', 'q8b_room'), ('rand', 'runs/codes_alt', 'q8b_rand'))}
R = dict(held_parts=HELD, a_layout={}, b_reach={})
allp = np.arange(len(NAMES))
for touch, key in ((False, 'all_pairs'), (True, 'pairs_with_held_part')):
    e = {m: round(rho(C, allp, touch), 4) for m, C in maps.items()}
    bs = {m: np.empty(NB) for m in maps}
    for k in range(NB):
        idx = RNG.integers(len(NAMES), size=len(NAMES))
        if touch and not np.isin(idx, H).any():
            idx[0] = H[0]
        for m, C in maps.items():
            bs[m][k] = rho(C, idx, touch)
    for m in maps:
        e[m + '_ci'] = [round(float(np.percentile(bs[m], q)), 4) for q in (2.5, 97.5)]
    for m in ('room', 'rand'):
        d = bs['body'] - bs[m]
        e[f'body_minus_{m}'] = round(e['body'] - e[m], 4)
        e[f'body_minus_{m}_ci'] = [round(float(np.percentile(d, q)), 4) for q in (2.5, 97.5)]
        e[f'body_minus_{m}_boot_p_le0'] = round(float((d <= 0).mean()), 4)
    e['n_pairs'] = int(len(pairs(allp, touch)[0]))
    R['a_layout'][key] = e


def boot2(part, v):
    ups = np.unique(part)
    g = [v[part == u] for u in ups]
    o = np.empty(NB)
    for k in range(NB):
        s = RNG.integers(len(ups), size=len(ups))
        o[k] = np.mean(np.concatenate([g[i][RNG.integers(len(g[i]), size=len(g[i]))] for i in s]))
    return [round(float(np.percentile(o, 2.5)), 3), round(float(np.percentile(o, 97.5)), 3)]


def load(arm):
    z = np.load(os.path.join(RUNS, arm, 'eval_held.npz'))
    return z['part'], z['dist'][:, -1].astype(float), z['q0']


def have(arm):
    return os.path.isfile(os.path.join(RUNS, arm, 'final.json'))


P, B, Q = [], [], []
for sd in (0, 1, 2, 3):
    sx = '' if sd == 0 else f'_s{sd}'
    b, r = 'q8b' + sx, 'q8b_room' + sx
    if not (have(b) and have(r)):
        R['b_reach'][f'seed{sd}'] = dict(pending=[a for a in (b, r) if not have(a)])
        continue
    pb, fb, qb = load(b)
    pr, fr, qr = load(r)
    same = bool((pb == pr).all() and np.allclose(qb, qr))
    d = 100 * (fb - fr)
    e = dict(arms=f'{b} - {r}', n=int(len(d)), same_episodes=same, body_cm=round(float(100 * fb.mean()), 2),
             room_cm=round(float(100 * fr.mean()), 2), diff_cm=round(float(d.mean()), 2), diff_cm_ci=boot2(pb, d),
             within5_diff=round(float(((fb < .05) * 1. - (fr < .05)).mean()), 4),
             within10_diff=round(float(((fb < .10) * 1. - (fr < .10)).mean()), 4),
             within10_diff_ci=boot2(pb, (fb < .10) * 1. - (fr < .10)),
             parts_body_closer=int(sum(d[pb == u].mean() < 0 for u in np.unique(pb))))
    e['per_part'] = {}
    for u in np.unique(pb):
        du = d[pb == u]
        bt = du[RNG.integers(len(du), size=(NB, len(du)))].mean(1)
        e['per_part'][NAMES[u]] = dict(diff_cm=round(float(du.mean()), 2),
                                       ci=[round(float(np.percentile(bt, 2.5)), 2), round(float(np.percentile(bt, 97.5)), 2)])
    R['b_reach'][f'seed{sd}'] = e
    P.append(pb), B.append(fb), Q.append(fr)
if P:
    pb, fb, fr = np.concatenate(P), np.concatenate(B), np.concatenate(Q)
    d = 100 * (fb - fr)
    R['b_reach']['pooled'] = dict(seeds=len(P), n=int(len(d)), diff_cm=round(float(d.mean()), 2), diff_cm_ci=boot2(pb, d),
                                  within10_diff=round(float(((fb < .10) * 1. - (fr < .10)).mean()), 4),
                                  within10_diff_ci=boot2(pb, (fb < .10) * 1. - (fr < .10)),
                                  per_part={NAMES[u]: round(float(d[pb == u].mean()), 2) for u in np.unique(pb)})
json.dump(R, open(OUT, 'w'), indent=1)
print(json.dumps({'a': R['a_layout'], 'b': {k: {kk: v for kk, v in e.items() if kk != 'per_part'} for k, e in R['b_reach'].items()}}, indent=1))
