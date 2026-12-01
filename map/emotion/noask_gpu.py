"""No-question body map of emotions, GPU part. Qwen3-8B, read-only except the injection check.
python noask_gpu.py MODEL_DIR BODYMAP_DIR OUT_DIR
  BODYMAP_DIR = the bodymap kit (probe.py, map_body_8b.npz): place-sentence strings are taken from probe.py verbatim.
Writes to OUT_DIR:
  story_mean.npy  [14, 20, nL, d] f16  mean over all tokens of each story (raw text, no chat template)    (PRIMARY pooling)
  story_last.npy  [14, 20, nL, d] f16  final-token state of each story
  place17.npy     [17, 32, nL, d] f16  the 17 map places x 32 mapfit wordings, final token (probe.py strings)
  place43.npy     [43, 32, nL, d] f16  the 43 parts (prompts.PARTS) x 32 wordings, final token
  inject.npz      z-codes at layer 30 of plain touch sentences ("Something touches my elbow."), clean and with each
                  emotion direction (layer 20, story mean-pool, minus neutral) added to the residual stream after layer 20
                  at every position, scales 1 and 4, plus a random direction of the same norm per emotion (seed 0)
  meta.json
Layers saved: LS below (hidden_states index; 0 = embeddings). 30 is probe.py's layer; 28 and 32 are the neighbours; 20 is
the injection layer. Map check: the 17-place map refit at 30 must reproduce map_body_8b.npz (corr > .99)."""
import json
import os
import re
import sys
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MD, BK, OUT = sys.argv[1:4]
CHECK = "--check" in sys.argv                    # CPU launch check: tiny random-weight model with Qwen3-8B's layer count
os.makedirs(OUT, exist_ok=True)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(1, BK)
import prompts as PR  # noqa: E402
from noask_stories import STORIES, check  # noqa: E402

assert not check(), check()
EMO = PR.EMOTIONS
assert sorted(STORIES) == sorted(EMO) and all(len(STORIES[e]) == 20 for e in EMO)
# probe.py's place strings, verbatim (exec of its own lines: PREFIX, WORD, NFIT/SUFFIX, PARTS17, WORD17)
src = open(os.path.join(BK, "probe.py")).read().splitlines()
ns = {}
i0 = next(k for k, l in enumerate(src) if l.startswith("PREFIX = "))
i1 = next(k for k, l in enumerate(src) if l.startswith("WORD17 = "))
exec("\n".join(src[i0:i1 + 1]), ns)
PREFIX, WORD, SUFFIX, PARTS17, WORD17, NFIT = ns["PREFIX"], ns["WORD"], ns["SUFFIX"], ns["PARTS17"], ns["WORD17"], ns["NFIT"]
assert len(WORD) == 32 and NFIT == 24 and len(PARTS17) == 17 and SUFFIX == "\nI feel it on my"
LS = [20, 28, 30, 32]
LINJ, LREAD = 20, 30
log = open(os.path.join(OUT, "log.txt"), "a")


def P(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    log.write(s + "\n")
    log.flush()


tok = AutoTokenizer.from_pretrained(MD)
tok.pad_token = tok.pad_token or tok.eos_token
if CHECK:
    from transformers import AutoConfig
    sa = [a for a in sys.argv if a.startswith("--seed=")]
    torch.manual_seed(int(sa[0].split("=")[1]) if sa else 0)
    cfg = AutoConfig.from_pretrained(MD)
    cfg.hidden_size, cfg.intermediate_size, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim = 64, 128, 4, 2, 16
    model = AutoModelForCausalLM.from_config(cfg).to(torch.float32).eval()
    DEV = "cpu"
else:
    model = AutoModelForCausalLM.from_pretrained(MD, dtype=torch.bfloat16).to("cuda").eval()
    DEV = "cuda"
P("model", MD, "layers", model.config.num_hidden_layers, "d", model.config.hidden_size)


@torch.no_grad()
def states(texts, bs=32):
    """final-token and mask-mean states at layers LS: two arrays [n, len(LS), d] fp32"""
    fin, mean = [], []
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i + bs], return_tensors="pt", padding=True, padding_side="left").to(DEV)
        hs = model(**enc, output_hidden_states=True).hidden_states
        H = torch.stack([hs[L] for L in LS], 1).float()                     # [b, nL, T, d]
        m = enc["attention_mask"][:, None, :, None].float()
        fin.append(H[:, :, -1].cpu())
        mean.append(((H * m).sum(2) / m.sum(2)).cpu())
    return torch.cat(fin).numpy(), torch.cat(mean).numpy()


t0 = time.time()
st = [s for e in EMO for s in STORIES[e]]
fin, mean = states(st)
np.save(os.path.join(OUT, "story_mean.npy"), mean.reshape(14, 20, len(LS), -1).astype(np.float16))
np.save(os.path.join(OUT, "story_last.npy"), fin.reshape(14, 20, len(LS), -1).astype(np.float16))
P("stories", mean.shape, round(time.time() - t0, 1), "s")
f17, _ = states([PREFIX + w.format(WORD17[p]) + SUFFIX for p in PARTS17 for w in WORD])
f17 = f17.reshape(17, 32, len(LS), -1)
np.save(os.path.join(OUT, "place17.npy"), f17.astype(np.float16))
places = [p[1] for p in PR.PARTS]
f43, _ = states([PREFIX + w.format(pw) + SUFFIX for pw in places for w in WORD])
np.save(os.path.join(OUT, "place43.npy"), f43.reshape(len(places), 32, len(LS), -1).astype(np.float16))
# map check at 30 against the stored map
mp = np.load(os.path.join(BK, "map_body_8b.npz"))
iL = LS.index(int(mp["L_map"]))
C = f17[:, :NFIT, iL].astype(np.float64).mean(1)
if CHECK:
    chk = dict(L_map=30, corr=None, check_run=True)
else:
    z = (C - mp["mu"]) @ mp["U"] / float(mp["s"])
    chk = dict(L_map=int(mp["L_map"]), corr=float(np.corrcoef(z.ravel(), mp["zc"].ravel())[0, 1]), max_abs=float(np.abs(z - mp["zc"]).max()))
P("MAP CHECK", chk)
if CHECK:
    rq = np.random.default_rng(1)
    mp = dict(U=np.linalg.qr(rq.standard_normal((f17.shape[-1], 16)))[0], mu=C.mean(0), s=1.0)
else:
    assert chk["corr"] > 0.99, chk

# ---- injection: emotion directions at layer 20 added while Qwen reads plain touch sentences ----
iI, iR = LS.index(LINJ), LS.index(LREAD)
d20 = mean.reshape(14, 20, len(LS), -1)[:, :, iI].mean(1)
d20 = d20 - d20[EMO.index("neutral")]                                      # [14, d]
touch = [w.format(pw) for pw in places for w in WORD[:8]]                  # plain sentences, no prefix, no suffix
assert all(not re.search(r"\n", s) for s in touch)
U, mu, s_ = mp["U"].astype(np.float32), mp["mu"].astype(np.float32), float(mp["s"])
ADD = {"v": None}


def hook(mod, inp, out):
    if ADD["v"] is None:
        return out
    if isinstance(out, tuple):
        return (out[0] + ADD["v"].to(out[0].dtype),) + tuple(out[1:])
    return out + ADD["v"].to(out.dtype)


hd = model.model.layers[LINJ - 1].register_forward_hook(hook)              # its output = hidden_states[LINJ]


def zread():
    f, _ = states(touch, bs=64)
    return ((f[:, iR] - mu) @ U / s_).astype(np.float32)                    # [n, 16]


z_clean = zread()
# sanity: the hook must change nothing when off and reproduce hidden_states[20] + v when on (checked via layer-30 change)
rng = np.random.default_rng(0)
Z = {}
for k, e in enumerate(EMO):
    if e == "neutral":
        continue
    nrm = float(np.linalg.norm(d20[k]))
    g = rng.standard_normal(d20.shape[1]).astype(np.float32)
    g *= nrm / np.linalg.norm(g)
    for tag, v in (("x1", d20[k]), ("x4", 4 * d20[k]), ("rand", g)):
        ADD["v"] = torch.tensor(v, dtype=torch.float32, device=DEV)
        Z[f"{e}|{tag}"] = zread() - z_clean
        ADD["v"] = None
    P("inject", e, "norm", round(nrm, 2), "mean |dz| x1", round(float(np.abs(Z[f'{e}|x1'].mean(0)).mean()), 4))
hd.remove()
z_off = zread()
assert np.abs(z_off - z_clean).max() < 1e-3, "hook left on"
np.savez(os.path.join(OUT, "inject.npz"), z_clean=z_clean, keys=np.array(list(Z)), dz=np.stack([Z[k] for k in Z]),
         d20_norm=np.linalg.norm(d20, axis=1))
json.dump(dict(layers=LS, inject_layer=LINJ, read_layer=LREAD, emotions=EMO, places43=places, parts17=PARTS17,
               n_stories=20, touch_sentences=len(touch), map_check=chk, model=MD, seconds=round(time.time() - t0, 1)),
          open(os.path.join(OUT, "meta.json"), "w"), indent=1)
P("DONE", round(time.time() - t0, 1), "s")
