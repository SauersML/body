"""Human bodily sensation maps from the open world_emBODY dataset (Volynets et al. 2019, Emotion; Zenodo 10.5281/zenodo.2645846).
Same emBODY tool and the same 14 states as Nummenmaa et al. 2014 (the 2014 data are only "available upon request").
Streams each subject's bodymaps/<id>.mat out of the 12 GB zip with HTTP range reads (nothing large is written to disk).
CPU:  python human_build.py CHUNK_DIR RANGES_TSV OUT_DIR [NTHREADS]
(A random 700-subject subset (seed 0, zip_offsets.py) was range-fetched
(fetch_ranges.py, network only) as raw zip member bytes; this script inflates them.)

Per subject .mat: resmat [522,171,14] = activation (left silhouette) minus deactivation (right silhouette), Gaussian-brush
reconstruction, cropped to one 522x171 body (emBODY matlab/embody_demo.m). Channel order = the demo's label order
(Neutral, Fear, Anger, Disgust, Sadness, Happiness, Surprise, Anxiety, Love, Depression, Contempt, Pride, Shame, Jealousy);
verified: subject 1's times[:,0] equals pheno.csv <Emotion>.ms in that order, and resmat2 is resmat reordered to the pheno.csv
order (Anger ... Envy) -- asserted below on every subject.
Exclusion (Nummenmaa 2014): subjects leaving more than mean + 2.5 SD of the body untouched (over all 14 maps) are dropped.
Outputs: regions.npz (label image, region names), subj_regions.npz (per subject x emotion x region mean of resmat inside
mask & region, plus untouched fraction, ids), pixel_stats.npz (sum, sumsq over kept subjects -> mean / t per pixel).
"""
import sys, io, os, csv, json, zipfile, threading, queue, numpy as np, scipy.io as sio
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prompts as PR

import struct, zlib
CH, TSV, OUT = sys.argv[1], sys.argv[2], sys.argv[3]; NT = int(sys.argv[4]) if len(sys.argv) > 4 else 8
RG = {int(l.split("\t")[0]): [int(x) for x in l.split("\t")[1:]] for l in open(TSV).read().splitlines() if l}


def member(sid):
    """raw local-header+data bytes -> the .mat bytes (deflate), checked against the central directory sizes."""
    b = open(os.path.join(CH, f"{sid}.bin"), "rb").read(); start, end, csz, fsz, meth = RG[sid]
    assert b[:4] == b"PK\x03\x04", "bad local header"
    n, m = struct.unpack("<HH", b[26:30]); data = b[30 + n + m: 30 + n + m + csz]
    assert b[30:30 + n].decode() == f"bodymaps/{sid}.mat"
    out = zlib.decompressobj(-15).decompress(data) if meth == 8 else data
    assert len(out) == fsz, (sid, len(out), fsz); return out
os.makedirs(OUT, exist_ok=True)
DEMO = ["neutral", "fear", "anger", "disgust", "sadness", "happiness", "surprise", "anxiety", "love", "depression",
        "contempt", "pride", "shame", "envy"]  # 'Jealousy' in the demo labels = 'Envy' in pheno.csv (Finnish 'kateus')
PHENO = ["anger", "fear", "disgust", "happiness", "sadness", "surprise", "neutral", "anxiety", "love", "depression",
         "contempt", "pride", "shame", "envy"]
IDX = [DEMO.index(e) for e in PR.EMOTIONS]            # resmat channel for each of our emotions
P2 = [DEMO.index(e) for e in PHENO]                    # resmat2[:,:,j] == resmat[:,:,P2[j]]

mask = np.array(Image.open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "mask.png"))) > 127
H, W = mask.shape; yy, xx = np.mgrid[:H, :W]
# front-body regions on the 522x171 emBODY silhouette, from the mask's row profile (mask_profile.py):
# crown 0, neck narrowest ~y72-80, shoulders/armpits ~y90-165, arms leave the torso at x<36 / x>133 from y~162,
# wrists ~y246-264, crotch ~y318, ankles ~y480.
lat = (xx < 36) | (xx > 133)
R = np.zeros((H, W), np.int8) - 1
def put(k, sel): R[sel & mask & (R < 0)] = k
NAMES = PR.REGIONS  # head face neck shoulders chest belly pelvis arms hands legs feet
put(0, yy < 28)                                              # head: crown/scalp/forehead top
put(1, yy < 71)                                              # face
put(2, (yy < 89))                                            # neck
put(3, (yy < 121) & ((xx < 52) | (xx > 118)))                # shoulders (lateral caps)
put(8, (yy >= 246) & (yy < 318) & lat)                       # hands (below wrists, lateral of torso)
put(7, (yy < 246) & lat)                                     # arms (upper arm to wrist)
put(4, yy < 181)                                             # chest
put(5, yy < 266)                                             # belly
put(6, yy < 318)                                             # pelvis (hips to crotch)
put(9, yy < 481)                                             # legs
put(10, yy >= 481)                                           # feet
assert (R[mask] >= 0).all()
np.savez(os.path.join(OUT, "regions.npz"), label=R, names=np.array(NAMES), mask=mask)
print("region pixel counts", {n: int((R == k).sum()) for k, n in enumerate(NAMES)}, flush=True)

ph = {r["subjID"]: r for r in csv.DictReader(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "human_raw", "pheno.csv")))}
ids = sorted(RG)
q = queue.Queue(); [q.put(i) for i in ids]
lock = threading.Lock(); res = {}; acc = dict(s=np.zeros((H, W, 14)), ss=np.zeros((H, W, 14)), n=0); errs = []
RM = [(R == k) for k in range(len(NAMES))]


def worker():
    while True:
        try: sid = q.get_nowait()
        except queue.Empty: return
        try:
            m = sio.loadmat(io.BytesIO(member(sid)))
            X, X2 = m["resmat"], m["resmat2"]
            assert np.allclose(X2, X[:, :, P2]), "resmat2 != reordered resmat"
            Y = X[:, :, IDX] * mask[:, :, None]                       # our emotion order, outside-body masked
            reg = np.stack([Y[r].mean(0) for r in RM], 1)             # [14, n_regions]
            untouched = float((Y[mask] == 0).mean())
            with lock:
                res[sid] = (reg, untouched); acc["s"] += Y; acc["ss"] += Y * Y; acc["n"] += 1
                if len(res) % 200 == 0: print(len(res), "subjects", flush=True)
        except Exception as e:
            with lock: errs.append((sid, repr(e)))


ts = [threading.Thread(target=worker) for _ in range(NT)]; [t.start() for t in ts]; [t.join() for t in ts]
print("loaded", len(res), "errors", len(errs), errs[:5], flush=True)
S = sorted(res); un = np.array([res[s][1] for s in S]); thr = un.mean() + 2.5 * un.std()
drop = [s for s, u in zip(S, un) if u > thr]
print(f"untouched mean {un.mean():.3f} sd {un.std():.3f} -> drop > {thr:.3f}: {len(drop)} subjects", flush=True)
# remove dropped subjects from the pixel sums (second read)
for sid in drop:
    Y = sio.loadmat(io.BytesIO(member(sid)))["resmat"][:, :, IDX] * mask[:, :, None]
    acc["s"] -= Y; acc["ss"] -= Y * Y; acc["n"] -= 1
keep = [s for s in S if s not in set(drop)]
np.savez(os.path.join(OUT, "subj_regions.npz"), ids=np.array(keep), reg=np.stack([res[s][0] for s in keep]).astype(np.float32),
         untouched=np.array([res[s][1] for s in keep]), country=np.array([ph[str(s)]["countryID"] for s in keep]),
         emotions=np.array(PR.EMOTIONS), regions=np.array(NAMES), dropped=np.array(drop), errors=json.dumps(errs))
n = acc["n"]; mean = acc["s"] / n; sd = np.sqrt(np.maximum(acc["ss"] / n - mean ** 2, 0) * n / (n - 1))
t = np.where(sd > 0, mean / (sd / np.sqrt(n)), 0)
np.savez(os.path.join(OUT, "pixel_stats.npz"), mean=mean.astype(np.float32), t=t.astype(np.float32), n=n, emotions=np.array(PR.EMOTIONS))
print("DONE n_kept", n, flush=True)
