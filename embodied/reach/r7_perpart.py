"""r7_perpart.py: the per-part body and room errors behind body_vs_room_r7.json, for the hero figure (paired dots need both
sides, the json keeps only the difference). Runs r7ana.py unchanged (its own json goes to a scratch path) and keeps, per part:
ridge mean log error (m) per map, controller mean log fingertip distance (m) per map. Asserts body - room equals the
published per_part values in body_vs_room_r7.json (tol 1e-4), so the published file stays the one source of the numbers.
python r7_perpart.py [RUNS_DIR]   (writes results/body_vs_room_r7_perpart.json)"""
import json
import runpy
import sys
import tempfile
from pathlib import Path

import numpy as np

K = Path(__file__).resolve().parent
RES = K / 'results'
RUNS = sys.argv[1] if len(sys.argv) > 1 else str(RES / 'per_run')  # needs each run's eval_held.npz (not in the repo)
SCR = Path(tempfile.gettempdir()) / 'r7ana_rerun.json'
sys.argv = ['r7ana.py', str(K), RUNS, str(SCR)]
G = runpy.run_path(str(K / 'r7ana.py'), run_name='r7ana')
PUB = json.load(open(RES / 'body_vs_room_r7.json'))
names = G['NAMES']
out = {'source': 'r7ana.py rerun; body - room asserted equal to body_vs_room_r7.json per_part (tol 1e-4)', 'units': 'mean log meters'}
ridge = {m: G['rid'][m] for m in ('body', 'room')}
ctl = {m: np.array([np.mean(G['logd'][m][i]) for i in range(len(names))]) for m in ('body', 'room')}
for key, d in (('ridge', ridge), ('controller', ctl)):
    pub = PUB[key]['test']['per_part']
    diff = d['body'] - d['room']
    assert all(abs(diff[i] - pub[n]) < 1e-4 for i, n in enumerate(names)), key
    out[key] = {n: {'body': round(float(d['body'][i]), 5), 'room': round(float(d['room'][i]), 5)} for i, n in enumerate(names)}
(RES / 'body_vs_room_r7_perpart.json').write_text(json.dumps(out, indent=1))
print('ok', len(names), 'parts; per-part diffs match the published json')
