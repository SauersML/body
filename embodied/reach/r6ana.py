"""bodyctl r6 per-arm results. python r6ana.py RUNS_DIR OUT_JSON
Per arm and split (held = 10 never-trained parts, seen = trained parts): mean final fingertip distance (cm),
within-5 cm and within-10 cm rates, each with a 95% two-level bootstrap CI (parts, then episodes within part).
Paired vs the derangement null (ARM_shuf, same seed, same episodes: same part + start pose): per part and pooled,
difference arm - null in cm and in within-5/10 rates, with CIs (per part: episode bootstrap; pooled: two-level).
Also seed-pooled q8b vs q8b_shuf (seeds present in both). Loads only eval_{held,seen}.npz + final.json."""
import json
import os
import sys

import numpy as np

RUNS, OUT = sys.argv[1], sys.argv[2]
NB = 4000
RNG = np.random.default_rng(0)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # parts.py, read only (part names)
try:
    import parts as PT
    NAMES = list(PT.NAMES)
except Exception:  # parts.py needs mujoco; its parts.json holds the same NAMES order (checked: 21 back of head, 22 left ear)
    NAMES = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'parts.json')))['names']


def name(i):
    return NAMES[i] if NAMES else str(int(i))


def boot2(part, vals):
    ups = np.unique(part)
    groups = [vals[part == u] for u in ups]
    out = np.empty(NB)
    for b in range(NB):
        gs = RNG.integers(len(ups), size=len(ups))
        out[b] = np.mean(np.concatenate([groups[g][RNG.integers(len(groups[g]), size=len(groups[g]))] for g in gs]))
    return [round(float(np.percentile(out, 2.5)), 4), round(float(np.percentile(out, 97.5)), 4)]


def boot1(vals):
    idx = RNG.integers(len(vals), size=(NB, len(vals)))
    m = vals[idx].mean(1)
    return [round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)]


def load(arm, split):
    z = np.load(os.path.join(RUNS, arm, f'eval_{split}.npz'))
    return z['part'], z['dist'][:, -1].astype(float), z['q0']


def summ(part, fin):
    cm = 100 * fin
    o5, o10 = (fin < 0.05).astype(float), (fin < 0.10).astype(float)
    e = dict(n=int(len(fin)), nparts=int(len(np.unique(part))),
             mean_cm=round(float(cm.mean()), 2), mean_cm_ci=boot2(part, cm),
             within5=round(float(o5.mean()), 4), within5_ci=boot2(part, o5),
             within10=round(float(o10.mean()), 4), within10_ci=boot2(part, o10))
    e['per_part'] = {name(u): dict(n=int((part == u).sum()), mean_cm=round(float(cm[part == u].mean()), 2),
                                   within5=round(float(o5[part == u].mean()), 3), within10=round(float(o10[part == u].mean()), 3))
                     for u in np.unique(part)}
    return e


def paired(pa, fa, fr):
    dcm = 100 * (fa - fr)
    d5 = (fa < 0.05).astype(float) - (fr < 0.05).astype(float)
    d10 = (fa < 0.10).astype(float) - (fr < 0.10).astype(float)
    e = dict(n=int(len(fa)), mean_cm_diff=round(float(dcm.mean()), 2), mean_cm_diff_ci=boot2(pa, dcm),
             within5_diff=round(float(d5.mean()), 4), within5_diff_ci=boot2(pa, d5),
             within10_diff=round(float(d10.mean()), 4), within10_diff_ci=boot2(pa, d10),
             parts_closer_than_null=int(sum(dcm[pa == u].mean() < 0 for u in np.unique(pa))))
    e['per_part'] = {name(u): dict(mean_cm_diff=round(float(dcm[pa == u].mean()), 2), mean_cm_diff_ci=boot1(dcm[pa == u]),
                                   within10_diff=round(float(d10[pa == u].mean()), 3))
                     for u in np.unique(pa)}
    return e


arms = sorted(a for a in os.listdir(RUNS) if os.path.isfile(os.path.join(RUNS, a, 'final.json')))
R = dict(arms={}, vs_null={}, missing=[])
for a in arms:
    f = json.load(open(os.path.join(RUNS, a, 'final.json')))
    R['arms'][a] = dict(iters=f.get('iters'), train_minutes=round(f.get('train_minutes', 0), 1))
    for s in ('held', 'seen'):
        p, fin, _ = load(a, s)
        R['arms'][a][s] = summ(p, fin)


def null_of(a):
    """q8b -> q8b_shuf, q8b_s1 -> q8b_shuf_s1, q8b_room/q8b_rand -> q8b_shuf (the derangement null, same episodes)."""
    base, sd = a, ''
    if a.rsplit('_s', 1)[-1].isdigit():
        base, sd = a.rsplit('_s', 1)
    model = base.split('_')[0]
    return model + '_shuf' + (f'_s{sd}' if sd else '')


for a in arms:
    if '_shuf' in a:
        continue
    n = null_of(a)
    if n is None:
        continue
    if n not in arms:
        R['missing'].append(f'{a} vs {n}')
        continue
    R['vs_null'][f'{a} - {n}'] = {}
    for s in ('held', 'seen'):
        pa, fa, qa = load(a, s)
        pr, fr, qr = load(n, s)
        same = bool((pa == pr).all() and np.allclose(qa, qr))
        e = paired(pa, fa, fr)
        e['same_episodes'] = same
        R['vs_null'][f'{a} - {n}'][s] = e

# seed-pooled q8b vs q8b_shuf: concatenate the paired seeds, parts as clusters
for b in ('q8b', 'q17b'):
    seeds = [('', '')] + [(f'_s{k}', f'_s{k}') for k in range(1, 10)]
    pairs = [(b + x, b + '_shuf' + y) for x, y in seeds if b + x in arms and b + '_shuf' + y in arms]
    if len(pairs) < 2:
        continue
    for s in ('held', 'seen'):
        P, FA, FR = [], [], []
        for x, y in pairs:
            pa, fa, _ = load(x, s)
            _, fr, _ = load(y, s)
            P.append(pa), FA.append(fa), FR.append(fr)
        e = paired(np.concatenate(P), np.concatenate(FA), np.concatenate(FR))
        e.pop('per_part')
        R['vs_null'].setdefault(f'{b} - {b}_shuf, seeds pooled ({len(pairs)})', {})[s] = e
json.dump(R, open(OUT, 'w'), indent=1)
print('| arm | split | mean cm [CI] | within 5 cm [CI] | within 10 cm [CI] |')
for a in arms:
    for s in ('held', 'seen'):
        e = R['arms'][a][s]
        print(f"| {a} | {s} | {e['mean_cm']:.1f} [{e['mean_cm_ci'][0]:.1f}, {e['mean_cm_ci'][1]:.1f}] | {e['within5']:.3f} "
              f"[{e['within5_ci'][0]:.3f}, {e['within5_ci'][1]:.3f}] | {e['within10']:.3f} [{e['within10_ci'][0]:.3f}, {e['within10_ci'][1]:.3f}] |")
print('| arm - null | split | d cm [CI] | d within5 [CI] | d within10 [CI] | parts closer | same eps |')
for k, v in R['vs_null'].items():
    for s, e in v.items():
        print(f"| {k} | {s} | {e['mean_cm_diff']:+.2f} [{e['mean_cm_diff_ci'][0]:+.2f}, {e['mean_cm_diff_ci'][1]:+.2f}] | "
              f"{e['within5_diff']:+.3f} [{e['within5_diff_ci'][0]:+.3f}, {e['within5_diff_ci'][1]:+.3f}] | "
              f"{e['within10_diff']:+.3f} [{e['within10_diff_ci'][0]:+.3f}, {e['within10_diff_ci'][1]:+.3f}] | "
              f"{e['parts_closer_than_null']} | {e.get('same_episodes', '-')} |")
print('missing', R['missing'])
