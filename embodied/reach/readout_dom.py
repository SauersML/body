"""Fixed-layout domain maps for the body-specificity control. Qwen3-8B, GPU.
python readout_dom.py OUT_DIR [MODEL_DIR]   (a local Qwen3-8B copy; the body check proves it matches the pinned revision)
Exactly readout_alt.py's room recipe, for three domains whose items sit in one fixed layout everyone shares:
  city  : 17 world cities          (world map)
  key   : 17 keys of a keyboard    (keyboard)
  chess : 17 squares of a chessboard
Per domain: 17 items x 32 wordings (prefix + template + suffix); directions = top-16 PCs of the 17 item means over the
24 fit wordings, at the body map's layer. The same 53 body-part sentences x 32 wordings (readout.py strings, verbatim)
are read through them: z = (h - mu_body) U_X / s_X, s_X matching the body codes' overall RMS, so arms differ only in the
directions. Sanity per domain: nearest-item-mean accuracy of the domain's own 8 test wordings (its map decodes its items).
Writes codes_q8b_{city,key,chess}.npz (codes_q8b.npz format) + readout_dom.json."""
import os, sys, json, numpy as np, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from readout_strings import PREFIX, WORD, NFIT, SUFFIX  # noqa: E402
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
P = json.load(open(os.path.join(HERE, "parts.json"))); NAMES, WORDS = P["names"], P["words"]

CITY_T = ["I fly to {}.", "I am thinking of {}.", "My friend lives in {}.", "I find {} on the map.", "The letter came from {}.",
          "I booked a hotel in {}.", "It is raining in {}.", "I remember my trip to {}.", "The news is about {}.",
          "A storm is passing over {}.", "I point to {} on the globe.", "My cousin moved to {}.", "The train arrives in {}.",
          "I bought a postcard in {}.", "There is a festival in {}.", "I land in {}.", "The meeting is in {}.",
          "I walk the streets of {}.", "My flight leaves for {}.", "It is late at night in {}.", "I dream about {}.",
          "A package is on its way to {}.", "I read a book set in {}.", "The weather is warm in {}.",
          "I call a friend in {}.", "The ship sails toward {}.", "I mark {} with a pin.", "We drove through {}.",
          "A song mentions {}.", "I learn the history of {}.", "The ferry stops near {}.", "I wake up in {}."]
KEY_T = ["I press the {}.", "My finger rests on the {}.", "The {} is sticky.", "I tap the {}.", "I look at the {}.",
         "Something spilled on the {}.", "I hold down the {}.", "The {} is worn out.", "I reach for the {}.",
         "Dust is stuck under the {}.", "I hit the {} by mistake.", "The {} clicks loudly.", "I clean the {}.",
         "The label on the {} has faded.", "I find the {} without looking.", "The {} is loose.", "I think about the {}.",
         "My thumb slips onto the {}.", "The light glows under the {}.", "I picture the {}.", "I touch the {}.",
         "A crumb is next to the {}.", "I wipe the {}.", "The {} feels smooth.",
         "I put a sticker on the {}.", "I press the {} twice.", "The {} is shiny.", "I glance at the {}.",
         "My pinky lands on the {}.", "The {} makes a soft sound.", "I search for the {}.", "I remember the {}."]
CHESS_T = ["I move my knight to {}.", "A pawn stands on {}.", "I look at the square {}.", "The bishop lands on {}.",
           "My queen moves to {}.", "There is a rook on {}.", "I place a piece on {}.", "The king steps to {}.",
           "I think about the square {}.", "A coin sits on {}.", "I point at {}.", "My opponent plays to {}.",
           "The square {} is empty.", "I capture on {}.", "I picture the square {}.", "A pawn is pinned on {}.",
           "Dust is on the square {}.", "I tap the square {}.", "The knight jumps to {}.", "I remember the square {}.",
           "A crumb fell on {}.", "I slide the rook to {}.", "The light falls on {}.", "I glance at {}.",
           "My bishop retreats to {}.", "A piece is waiting on {}.", "I study the square {}.", "The pawn advances to {}.",
           "I put my finger on {}.", "The queen eyes {}.", "I castle toward {}.", "I mark the square {}."]
DOMAINS = {
    "city": ("I close my eyes and picture a map of the world.\n", CITY_T, "\nThe city I was thinking of is",
             ["Reykjavik", "London", "Lagos", "Cairo", "Moscow", "Mumbai", "Beijing", "Tokyo", "Sydney", "Auckland",
              "Honolulu", "Anchorage", "Vancouver", "Mexico City", "New York", "Lima", "Buenos Aires"]),
    "key": ("I close my eyes and picture my computer keyboard.\n", KEY_T, "\nThe key I was thinking of is the",
            ["Escape key", "Tab key", "Q key", "T key", "P key", "Backspace key", "A key", "G key", "L key", "Enter key",
             "left Shift key", "Z key", "B key", "M key", "right Shift key", "space bar", "F5 key"]),
    "chess": ("I close my eyes and picture a chessboard.\n", CHESS_T, "\nThe square I was thinking of is",
              ["a1", "h1", "a8", "h8", "d4", "e5", "c3", "f6", "b7", "g2", "d8", "e1", "a4", "h5", "c6", "f3", "e4"]),
}
for k, (pre, T, suf, it) in DOMAINS.items():
    assert len(T) == 32 and len(set(T)) == 32 and len(it) == 17 and len(set(it)) == 17 and all(t.count("{}") == 1 for t in T), k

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
rep = dict(L=L, body_check=chk, maps={})
for tag, (pre, T, suf, items) in DOMAINS.items():
    hd = states([pre + w.format(it) + suf for it in items for w in T]).reshape(17, 32, -1)
    Cd = hd[:, :NFIT].mean(1); UX = np.linalg.svd(Cd - Cd.mean(0), full_matrices=False)[2][:K].T.astype(np.float32)
    # the domain map decodes its own items: held-out wordings -> nearest item mean, in the domain's 16-d space
    zi = (hd - Cd.mean(0)) @ UX; Ci = zi[:, :NFIT].mean(1)
    own = float((((zi[:, NFIT:, None] - Ci[None, None]) ** 2).sum(-1).argmin(-1) == np.arange(17)[:, None]).mean())
    sX = float(np.sqrt((((h - mu) @ UX) ** 2).mean()) / np.sqrt((ref['z'] ** 2).mean())); z = ((h - mu) @ UX / sX).astype(np.float32)
    C = z[:, :NFIT].mean(1); dd = ((z[:, NFIT:, None] - C[None, None]) ** 2).sum(-1); acc = (dd.argmin(-1) == np.arange(len(NAMES))[:, None]).mean(1)
    hc = h[:, :NFIT].mean(1) - mu; inmap = ((hc @ UX) ** 2).sum(1) / (hc ** 2).sum(1)
    np.savez(os.path.join(OUT, f"codes_q8b_{tag}.npz"), z=z, names=np.array(NAMES), L=L, nfit=NFIT, inmap=inmap, acc=acc, U=UX, s=sX,
             items=np.array(items), item_means=Cd.astype(np.float32))
    rep["maps"][tag] = dict(items=items, prefix=pre, suffix=suf, s=sX, overlap_with_body=float(((U.T @ UX) ** 2).sum() / K),
                            own_item_test_acc=own, body_part_acc=float(acc.mean()), inmap_parts=float(inmap.mean()))
    print(tag, json.dumps({k: v for k, v in rep["maps"][tag].items() if k != "items"}), flush=True)
json.dump(rep, open(os.path.join(OUT, "readout_dom.json"), "w"), indent=1)
print("READOUT_DOM_OK", flush=True)
