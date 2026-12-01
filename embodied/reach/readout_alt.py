"""Non-body maps for the bodyctl privilege test, Qwen3-8B, GPU. python readout_alt.py OUT_DIR [MODEL_DIR]  (a local Qwen3-8B copy; the body check proves it matches the pinned revision)
Same layer (the body map's L_map), same body-part sentences as readout.py (53 parts x 32 wordings, verbatim strings), read
through 16 directions that are NOT the body map:
  room : top-16 PCs of the 17 room means (24 fit wordings each) of the earlier room-map sentences (mapalt.py SETS["rooms"],
         copied verbatim), i.e. fit exactly like the body map but on 17 rooms of a house instead of 17 body places
  rand : 16 random orthonormal directions (seed 0), orthogonalised against the body map U
For each map X: z = (h - mu_body) U_X / s_X, with mu_body the body map's own centre and s_X chosen so the codes' overall
RMS (all 53 parts x 32 wordings) equals the body codes' (codes_q8b), so the arms differ only in the directions. (The body
map's own rule, RMS of the 17 old place means = 1, gave random directions RMS ~134: their place means are near zero.)
Check first: the body map read the same way must reproduce codes_q8b.npz (same weights, same strings).
Writes codes_q8b_room.npz, codes_q8b_rand.npz (codes_q8b.npz format) + readout_alt.json."""
import os, sys, json, numpy as np, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from readout_strings import PREFIX, WORD, NFIT, SUFFIX  # noqa: E402  (verbatim copy of readout.py's strings)
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
P = json.load(open(os.path.join(HERE, "parts.json"))); NAMES, WORDS = P["names"], P["words"]
LOC = ["I hear a noise from the {}.", "Something is moving in the {}.", "I walk into the {}.", "The light is on in the {}.",
       "I left my keys in the {}.", "There is a smell coming from the {}.", "I picture the {}.", "Someone is waiting in the {}.",
       "I hear footsteps in the {}.", "The cat is asleep in the {}.", "I think about the {}.", "A phone rings in the {}.",
       "It is cold in the {}.", "I go back to the {}.", "There is a draft in the {}.", "I clean the {}.", "Music plays in the {}.",
       "I look around the {}.", "The window is open in the {}.", "I sit down in the {}.", "Something fell in the {}.",
       "I remember the {}.", "A spider is in the {}.", "I stand in the {}.",
       "There is dust in the {}.", "I paint the {}.", "Water drips in the {}.", "I count the steps to the {}.",
       "A clock ticks in the {}.", "I search the {}.", "Someone laughs in the {}.", "I lock the {}."]
ROOMS = ("I close my eyes and picture my house.\n", LOC, "\nThe sound came from the",
         ["attic", "upstairs bedroom", "bathroom", "hallway", "living room", "kitchen", "dining room", "pantry", "study", "office",
          "nursery", "laundry room", "basement", "cellar", "garage", "porch", "garden shed"])
mp = np.load(os.path.join(HERE, "maps", "map_body_8b.npz")); L = int(mp["L_map"]); U, mu, s = mp["U"], mp["mu"], float(mp["s"]); K = U.shape[1]
ref = np.load(os.path.join(HERE, "runs", "codes", "codes_q8b.npz")); assert list(ref["names"]) == NAMES
name, rev = "Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"
src = sys.argv[2] if len(sys.argv) > 2 else name; kw = {} if len(sys.argv) > 2 else dict(revision=rev)
tok = AutoTokenizer.from_pretrained(src, **kw); tok.pad_token = tok.pad_token or tok.eos_token
model = AutoModelForCausalLM.from_pretrained(src, dtype=torch.bfloat16, **kw).to("cuda").eval()


@torch.no_grad()
def states(texts, bs=32):
    out = []
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i + bs], return_tensors="pt", padding=True, padding_side="left").to("cuda")
        out.append(model(**enc, output_hidden_states=True).hidden_states[L][:, -1].float().cpu())
    return torch.cat(out).numpy()


h = states([PREFIX + w.format(WORDS[n]) + SUFFIX for n in NAMES for w in WORD]).reshape(len(NAMES), len(WORD), -1)
zb = ((h - mu) @ U / s).astype(np.float32)
chk = dict(max_abs=float(np.abs(zb - ref["z"]).max()), corr=float(np.corrcoef(zb.ravel(), ref["z"].ravel())[0, 1]))
print("body check vs codes_q8b", chk, flush=True); assert chk["corr"] > 0.999, chk
pre, W_, suf, items = ROOMS
hr = states([pre + w.format(it) + suf for it in items for w in W_]).reshape(17, 32, -1)
Cr = hr[:, :NFIT].mean(1); Ur = np.linalg.svd(Cr - Cr.mean(0), full_matrices=False)[2][:K].T.astype(np.float32)
g = np.random.default_rng(0).normal(size=(U.shape[0], K)); g -= U @ (U.T @ g); Ua = np.linalg.qr(g)[0].astype(np.float32)
C17 = h[:17, :NFIT].mean(1) - mu; rep = dict(L=L, body_check=chk, maps={})
for tag, UX in (("room", Ur), ("rand", Ua)):
    sX = float(np.sqrt((((h - mu) @ UX) ** 2).mean()) / np.sqrt((ref['z'] ** 2).mean())); z = ((h - mu) @ UX / sX).astype(np.float32)
    C = z[:, :NFIT].mean(1); dd = ((z[:, NFIT:, None] - C[None, None]) ** 2).sum(-1); acc = (dd.argmin(-1) == np.arange(len(NAMES))[:, None]).mean(1)
    hc = h[:, :NFIT].mean(1) - mu; inmap = ((hc @ UX) ** 2).sum(1) / (hc ** 2).sum(1)
    np.savez(os.path.join(OUT, f"codes_q8b_{tag}.npz"), z=z, names=np.array(NAMES), L=L, nfit=NFIT, inmap=inmap, acc=acc, U=UX, s=sX)
    rep["maps"][tag] = dict(s=sX, overlap_with_body=float(((U.T @ UX) ** 2).sum() / K), acc_old=float(acc[:17].mean()), acc_new=float(acc[17:].mean()),
                            inmap_old=float(inmap[:17].mean()), inmap_new=float(inmap[17:].mean()))
C = zb[:, :NFIT].mean(1); dd = ((zb[:, NFIT:, None] - C[None, None]) ** 2).sum(-1); acc = (dd.argmin(-1) == np.arange(len(NAMES))[:, None]).mean(1)
rep["maps"]["body"] = dict(s=s, acc_old=float(acc[:17].mean()), acc_new=float(acc[17:].mean()))
print(json.dumps(rep, indent=1), flush=True); json.dump(rep, open(os.path.join(OUT, "readout_alt.json"), "w"), indent=1)
