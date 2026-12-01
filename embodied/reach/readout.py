"""Qwen's body-map readout for every named part (GPU).
python readout.py OUT_DIR
For each model and its EXISTING map (directions fit in the line from plain text on the 17 places; nothing is refit here):
  text = PREFIX + wording(part) + SUFFIX, final-token residual after layer L_map (the state where the map was fit, which
  predicts the part's name), z = U^T (h - mu) / s  -> 16 numbers per (part, wording).
32 wordings: 24 'fit' wordings (the ones the line fit U on; training draws from these) and 8 'test' wordings (eval).
Check: for the 17 old places the mean over fit wordings must reproduce the stored place codes zc.
Strings are copied verbatim from the body-map fit (PREFIX, WORD, SUFFIX)."""
import os, sys, json, numpy as np, torch
from transformers import AutoTokenizer, AutoModelForCausalLM

OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True); HERE = os.path.dirname(os.path.abspath(__file__))
PREFIX = "I close my eyes and pay attention to how my body feels.\n"
WORD = ["Something touches my {}.", "I feel a light tap on my {}.", "A feather brushes my {}.", "There is an itch on my {}.",
        "Someone presses on my {}.", "Someone pokes my {}.", "A cold drop lands on my {}.", "I feel warmth on my {}.",
        "A mosquito bites my {}.", "I bump my {}.", "My {} aches.", "A ball hits my {}.", "Someone rests a hand on my {}.",
        "The doctor touches my {}.", "I feel pressure on my {}.", "A bee lands on my {}.", "Something tickles my {}.",
        "Sunlight warms my {}.", "An ice cube touches my {}.", "Something scratches my {}.", "I reach out and touch my {}.",
        "I move my hand to my {}.", "My fingertip presses my {}.", "I rub my {}.",
        "A drop of water runs down my {}.", "I feel a gentle squeeze on my {}.", "Something brushes against my {}.",
        "A breeze cools my {}.", "I put my fingers on my {}.", "A spider crawls onto my {}.", "My {} tingles.", "I tap my {}."]
NFIT = 24; SUFFIX = "\nI feel it on my"
P = json.load(open(os.path.join(HERE, "parts.json")))  # names + words, written by parts.py
NAMES, WORDS = P["names"], P["words"]
MODELS = [("q17b", "Qwen/Qwen3-1.7B-Base", None, os.path.join(HERE, "maps", "map_q17.npz")),
          ("q8b", "Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218", os.path.join(HERE, "maps", "map_body_8b.npz"))]


@torch.no_grad()
def states(model, tok, texts, L, bs=32):
    out = []
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i + bs], return_tensors="pt", padding=True, padding_side="left").to("cuda")
        o = model(**enc, output_hidden_states=True)
        out.append(o.hidden_states[L][:, -1].float().cpu())
    return torch.cat(out).numpy()


for tag, name, rev, mpath in MODELS:
    mp = np.load(mpath); L = int(mp["L_map"]); U, mu, s, zc = mp["U"], mp["mu"], float(mp["s"]), mp["zc"]
    tok = AutoTokenizer.from_pretrained(name, revision=rev); tok.pad_token = tok.pad_token or tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, revision=rev, dtype=torch.bfloat16).to("cuda").eval()
    texts = [PREFIX + w.format(WORDS[n]) + SUFFIX for n in NAMES for w in WORD]
    h = states(model, tok, texts, L).reshape(len(NAMES), len(WORD), -1)
    z = ((h - mu) @ U / s).astype(np.float32)  # [P, 32, 16]
    z17 = z[:17, :NFIT].mean(1)
    chk = dict(max_abs=float(np.abs(z17 - zc).max()), rms_err=float(np.sqrt(((z17 - zc) ** 2).mean())), rms_code=float(np.sqrt((zc ** 2).mean())),
               corr=float(np.corrcoef(z17.ravel(), zc.ravel())[0, 1]))
    # how much of each part's state lies in the map's 16 directions (old vs new parts)
    hc = h[:, :NFIT].mean(1) - mu; inmap = ((hc @ U) ** 2).sum(1) / (hc ** 2).sum(1)
    # nearest-centroid decoding of test wordings among all 53 parts, inside the 16-D map
    C = z[:, :NFIT].mean(1); dd = ((z[:, NFIT:, None] - C[None, None]) ** 2).sum(-1); acc = (dd.argmin(-1) == np.arange(len(NAMES))[:, None]).mean(1)
    np.savez(os.path.join(OUT, f"codes_{tag}.npz"), z=z, names=np.array(NAMES), L=L, nfit=NFIT, inmap=inmap, acc=acc)
    rep = dict(model=name, rev=rev, L=L, check=chk, acc_old=float(acc[:17].mean()), acc_new=float(acc[17:].mean()),
               inmap_old=float(inmap[:17].mean()), inmap_new=float(inmap[17:].mean()))
    print(json.dumps(rep), flush=True); json.dump(rep, open(os.path.join(OUT, f"codes_{tag}.json"), "w"), indent=1)
    del model; torch.cuda.empty_cache()
