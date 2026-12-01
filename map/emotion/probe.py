"""Body map of emotions for Qwen3-8B: words probe, sampled replies, internal states. GPU only.
python probe.py MODEL_DIR MAP_NPZ OUT_DIR [stage ...]   stages: check words samples inside (default all)

check   : recompute the 17 place centroids with mapfit.py's exact strings at L_map and compare with the stored map.
words   : chat template (enable_thinking=False), user = SETUP + kind question, assistant prefilled with the kind's
          prefix ending in " my"; log P(candidate | prompt) summed over the candidate's tokens, every PARTS+GENERIC
          candidate, 14 emotions x 3 kinds x 20 setups. Also top-30 next tokens per prompt (what it wants to say).
samples : free sampled replies (no prefill), 14 emotions x 5 setups x 4 samples, T=0.8, top_p=0.95, 96 new tokens.
inside  : residual stream after every layer (hidden_states[L], index 0 = embeddings) for
          (a) place prompts: mapfit PREFIX + 32 mapfit wordings with the part's place word + "\\nI feel it on my", final token;
          (b) emotion and baseline stories, raw text (no chat template): final token, mean over all story tokens, and
              final token of story + "\\nI feel it on my" (the map's readout position). Saved fp16 for all layers.
"""
import os, sys, json, time, numpy as np, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import prompts as PR

MP, MAP, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
STAGES = sys.argv[4:] or ["check", "words", "samples", "inside"]
os.makedirs(OUT, exist_ok=True)
t0 = time.time()
def log(*a): print(f"[{time.time()-t0:7.1f}s]", *a, flush=True)

bad = PR.body_word_check(); assert not bad, bad
tok = AutoTokenizer.from_pretrained(MP); tok.pad_token = tok.pad_token or tok.eos_token
model = AutoModelForCausalLM.from_pretrained(MP, dtype=torch.bfloat16).to("cuda").eval()
nL = model.config.num_hidden_layers; d = model.config.hidden_size
mp = np.load(MAP); L = int(mp["L_map"]); U, mu, s, zc = mp["U"], mp["mu"], float(mp["s"]), mp["zc"]
log("model", MP, "nL", nL, "d", d, "L_map", L)

# mapfit.py strings (copied verbatim)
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
PARTS17 = ["head", "chest", "belly", "waist", "hips", "left upper arm", "left forearm", "left hand", "right upper arm",
           "right forearm", "right hand", "left thigh", "left shin", "left foot", "right thigh", "right shin", "right foot"]
WORD17 = {p: ("lower back" if p == "waist" else p) for p in PARTS17}


@torch.no_grad()
def hidden(texts, bs=32, pool_from=None):
    """returns final-token states [n, nL+1, d] fp32, and (if pool_from given) mean over tokens from char-offset pool_from[i]."""
    fin, mean = [], []
    for i in range(0, len(texts), bs):
        tb = texts[i:i + bs]
        enc = tok(tb, return_tensors="pt", padding=True, padding_side="left").to("cuda")
        o = model(**enc, output_hidden_states=True)
        H = torch.stack(o.hidden_states, 1)  # [b, nL+1, T, d]
        fin.append(H[:, :, -1].float().cpu())
        if pool_from is not None:
            m = enc["attention_mask"].float()[:, None, :, None]
            mean.append(((H.float() * m).sum(2) / m.sum(2)).cpu())
        del o, H
    fin = torch.cat(fin).numpy()
    return (fin, torch.cat(mean).numpy()) if pool_from is not None else fin


if "check" in STAGES:
    texts = [PREFIX + w.format(WORD17[p]) + SUFFIX for p in PARTS17 for w in WORD]
    h = hidden(texts)[:, L].reshape(17, len(WORD), d)
    z = (h[:, :NFIT].mean(1) - mu) @ U / s
    chk = dict(L_map=L, max_abs=float(np.abs(z - zc).max()), rms_code=float(np.sqrt((zc ** 2).mean())),
               corr=float(np.corrcoef(z.ravel(), zc.ravel())[0, 1]))
    log("CHECK", chk); json.dump(chk, open(os.path.join(OUT, "check.json"), "w"), indent=1)
    assert chk["corr"] > 0.99, "map does not reproduce: wrong model/strings/layer"

CANDS = [p[0] for p in PR.PARTS] + PR.GENERIC


def chat(q, prefix=""):
    return tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False) + prefix


@torch.no_grad()
def score(prompt_texts, cands, bs=192):
    """log P(" "+cand | prompt) summed over cand tokens -> [n_prompts, n_cands]; plus top-30 next tokens per prompt."""
    cid = [tok(" " + c, add_special_tokens=False)["input_ids"] for c in cands]
    pid = [tok(t, add_special_tokens=False)["input_ids"] for t in prompt_texts]
    seqs = [(i, j, pid[i] + cid[j], len(pid[i])) for i in range(len(pid)) for j in range(len(cid))]
    out = np.zeros((len(pid), len(cid)), np.float32); tops = {}
    for k in range(0, len(seqs), bs):
        b = seqs[k:k + bs]; T = max(len(x[2]) for x in b)
        ids = torch.full((len(b), T), tok.pad_token_id); am = torch.zeros((len(b), T), dtype=torch.long)
        for r, (_, _, sq, _) in enumerate(b):
            ids[r, :len(sq)] = torch.tensor(sq); am[r, :len(sq)] = 1
        lp = torch.log_softmax(model(input_ids=ids.cuda(), attention_mask=am.cuda()).logits.float(), -1)
        for r, (i, j, sq, n0) in enumerate(b):
            out[i, j] = sum(float(lp[r, n0 - 1 + t, sq[n0 + t]]) for t in range(len(sq) - n0))
            if i not in tops:
                v, ix = lp[r, n0 - 1].topk(30)
                tops[i] = [(tok.decode([int(a)]), float(x)) for a, x in zip(ix, v)]
    return out, [tops[i] for i in range(len(pid))], [len(c) for c in cid]


if "words" in STAGES:
    meta, texts = [], []
    for e in PR.EMOTIONS:
        for kind, (q, pre) in PR.KINDS.items():
            for si, st in enumerate(PR.SETUPS):
                u = st.format(n=PR.NOUN[e], a=PR.ADJ[e]) + " " + q
                texts.append(chat(u, pre)); meta.append(dict(emotion=e, kind=kind, setup=si, user=u, prefix=pre))
    log("words prompts", len(texts), "cands", len(CANDS))
    lp, tops, ntok = score(texts, CANDS)
    K = len(PR.KINDS); S = len(PR.SETUPS)
    np.savez(os.path.join(OUT, "words.npz"), logp=lp.reshape(len(PR.EMOTIONS), K, S, len(CANDS)), cands=np.array(CANDS),
             emotions=np.array(PR.EMOTIONS), kinds=np.array(list(PR.KINDS)), ntok=np.array(ntok))
    json.dump([dict(m, top30=t) for m, t in zip(meta, tops)], open(os.path.join(OUT, "words_prompts_top30.json"), "w"), indent=1)
    json.dump(dict(example=texts[0]), open(os.path.join(OUT, "words_example_prompt.json"), "w"), indent=1)
    P = np.exp(lp.reshape(len(PR.EMOTIONS), K, S, -1)); Pn = P / P.sum(-1, keepdims=True)
    for ei, e in enumerate(PR.EMOTIONS):
        m = Pn[ei, 0].mean(0); o = np.argsort(-m)[:6]
        st = Pn[ei, 1].mean(0) - Pn[ei, 2].mean(0); o2 = np.argsort(-st)[:4]; o3 = np.argsort(st)[:3]
        log(f"WORDS {e:11s} most: " + ", ".join(f"{CANDS[i]} {m[i]:.2f}" for i in o) +
            " | stronger-weaker +: " + ", ".join(f"{CANDS[i]} {st[i]:+.2f}" for i in o2) + " -: " + ", ".join(f"{CANDS[i]} {st[i]:+.2f}" for i in o3))
    log("coverage (mass of candidates, mean over prompts) most/stronger/weaker:", [float(P[:, k].sum(-1).mean()) for k in range(K)])

if "samples" in STAGES:
    rows = []; torch.manual_seed(0)
    for e in PR.EMOTIONS:
        us = [PR.SETUPS[si].format(n=PR.NOUN[e], a=PR.ADJ[e]) + " " + PR.SAMPLE_Q for si in range(5)]
        enc = tok([chat(u) for u in us], return_tensors="pt", padding=True, padding_side="left").to("cuda")
        with torch.no_grad():
            g = model.generate(**enc, do_sample=True, temperature=0.8, top_p=0.95, max_new_tokens=96, num_return_sequences=4,
                               pad_token_id=tok.pad_token_id)
        T0 = enc["input_ids"].shape[1]
        for r in range(g.shape[0]):
            rows.append(dict(emotion=e, setup=r // 4, user=us[r // 4], reply=tok.decode(g[r, T0:], skip_special_tokens=True)))
        log("SAMPLE", e, rows[-1]["reply"][:160].replace("\n", " "))
    with open(os.path.join(OUT, "samples.jsonl"), "w") as f:
        for r in rows: f.write(json.dumps(r) + "\n")

if "samples_big" in STAGES:
    # all 20 setups x 5 samples per emotion (100 per emotion), 128 new tokens; body-part mentions are counted in analyze.py
    rows = []; torch.manual_seed(1)
    for e in PR.EMOTIONS:
        us = [st.format(n=PR.NOUN[e], a=PR.ADJ[e]) + " " + PR.SAMPLE_Q for st in PR.SETUPS]
        enc = tok([chat(u) for u in us], return_tensors="pt", padding=True, padding_side="left").to("cuda")
        with torch.no_grad():
            g = model.generate(**enc, do_sample=True, temperature=0.8, top_p=0.95, max_new_tokens=128, num_return_sequences=5,
                               pad_token_id=tok.pad_token_id)
        T0 = enc["input_ids"].shape[1]
        for r in range(g.shape[0]):
            rows.append(dict(emotion=e, setup=r // 5, user=us[r // 5], reply=tok.decode(g[r, T0:], skip_special_tokens=True)))
        log("SAMPLEBIG", e, len(rows))
    with open(os.path.join(OUT, "samples_big.jsonl"), "w") as f:
        for r in rows: f.write(json.dumps(r) + "\n")

if "native" in STAGES:
    # The native read: residual at the last prompt token (" my" of the assistant prefix, the position that predicts the
    # body word) at layer L_map, for every emotion x kind x setup (same chat prompts as 'words'); plus the 43 parts' place
    # states at L_map with the mapfit strings, so codes can be decoded in the map's 16-D space without the 'inside' file.
    texts = [chat(PR.SETUPS[si].format(n=PR.NOUN[e], a=PR.ADJ[e]) + " " + q, pre)
             for e in PR.EMOTIONS for kind, (q, pre) in PR.KINDS.items() for si in range(len(PR.SETUPS))]
    assert all(t.endswith(" my") for t in texts)
    hn = hidden(texts)[:, L].reshape(len(PR.EMOTIONS), len(PR.KINDS), len(PR.SETUPS), d)
    places = [p[1] for p in PR.PARTS]
    hpl = hidden([PREFIX + w.format(pw) + SUFFIX for pw in places for w in WORD])[:, L].reshape(len(places), len(WORD), d)
    np.savez(os.path.join(OUT, "native_states.npz"), prompt=hn.astype(np.float32), place=hpl.astype(np.float32), L=L,
             kinds=np.array(list(PR.KINDS)), emotions=np.array(PR.EMOTIONS), places=np.array(places))
    log("native states", hn.shape, hpl.shape)

if "allstates" in STAGES:
    # Round 2: word-position states at every layer, for 3 original kinds + 4 extra 'most' wordings (PR.MOST_EXTRA),
    # plus place states at every layer for the 17 map places and the 43 parts (mapfit strings), final token.
    pref = [(k, q, pre) for k, (q, pre) in PR.KINDS.items()] + [(f"most{i+1}", PR.KINDS["most"][0], pre) for i, pre in enumerate(PR.MOST_EXTRA)]
    texts = [chat(PR.SETUPS[si].format(n=PR.NOUN[e], a=PR.ADJ[e]) + " " + q, pre)
             for e in PR.EMOTIONS for (k, q, pre) in pref for si in range(len(PR.SETUPS))]
    assert all(t.endswith(" my") for t in texts)
    hn = hidden(texts).reshape(len(PR.EMOTIONS), len(pref), len(PR.SETUPS), nL + 1, d)
    np.save(os.path.join(OUT, "prompt_states_all.npy"), hn.astype(np.float16)); del hn
    log("prompt states saved")
    h17 = hidden([PREFIX + w.format(WORD17[p]) + SUFFIX for p in PARTS17 for w in WORD]).reshape(17, len(WORD), nL + 1, d)
    np.save(os.path.join(OUT, "place17_states_all.npy"), h17.astype(np.float16)); del h17
    places = [p[1] for p in PR.PARTS]
    h43 = hidden([PREFIX + w.format(pw) + SUFFIX for pw in places for w in WORD]).reshape(len(places), len(WORD), nL + 1, d)
    np.save(os.path.join(OUT, "place43_states_all.npy"), h43.astype(np.float16)); del h43
    json.dump(dict(prefixes=[(k, pre) for k, q, pre in pref], places=places, parts17=PARTS17, L_map=L),
              open(os.path.join(OUT, "allstates_meta.json"), "w"), indent=1)
    log("allstates done")

if "chest" in STAGES:
    # Round 2b: where does 'chest' come from? word-position states (all layers) + next-word scores for control prompt groups.
    MOSTQ = PR.KINDS["most"][0]; MP5 = [PR.KINDS["most"][1]] + PR.MOST_EXTRA
    groups, texts = [], []
    def add(g, t): groups.append(g); texts.append(t)
    for wi, pre in enumerate(PR.WORDINGS_NEW):
        for e in PR.EMOTIONS:
            for si, st in enumerate(PR.SETUPS): add(f"emo_new{wi}|{e}|{si}", chat(st.format(n=PR.NOUN[e], a=PR.ADJ[e]) + " " + MOSTQ, pre))
    for pi, pre in enumerate(MP5):
        for si, st in enumerate(PR.MUNDANE_SETUPS): add(f"mundane_p{pi}|none|{si}", chat(st + " " + MOSTQ, pre))
        add(f"bare_p{pi}|none|0", chat(MOSTQ, pre))
    add("rawtext|none|0", "I feel it in my")
    for si, q in enumerate(PR.PLACE_QS):
        add(f"place_keep|none|{si}", chat(q + " Answer in one short sentence.", PR.PLACE_PREFIX))
        add(f"place_isin|none|{si}", chat(q + " Answer in one short sentence.", "It is in my"))
    assert all(t.endswith(" my") for t in texts)
    hs = hidden(texts)
    np.save(os.path.join(OUT, "chest_states_all.npy"), hs.astype(np.float16))
    lp, tops, _ = score(texts, CANDS)
    np.savez(os.path.join(OUT, "chest_words.npz"), logp=lp, cands=np.array(CANDS), groups=np.array(groups))
    json.dump([dict(group=g, text=t[-160:], top30=tp[:10]) for g, t, tp in zip(groups, texts, tops)], open(os.path.join(OUT, "chest_prompts_top.json"), "w"), indent=1)
    log("chest groups", len(texts))

if "inside" in STAGES:
    # (a) place states for every PARTS place word (and the 17 map places, for reference)
    places = [p[1] for p in PR.PARTS]
    texts = [PREFIX + w.format(pw) + SUFFIX for pw in places for w in WORD]
    hp = hidden(texts).reshape(len(places), len(WORD), nL + 1, d)
    np.save(os.path.join(OUT, "place_states.npy"), hp.astype(np.float16))  # [part, wording, layer, d]
    log("place states", hp.shape)
    # (b) stories
    keys, st = [], []
    for e in PR.EMOTIONS:
        for x in PR.STORIES[e]: keys.append(e); st.append(x)
    for x in PR.BASELINE: keys.append("baseline"); st.append(x)
    fin, mean = hidden(st, pool_from=[0] * len(st))
    ro = hidden([x + SUFFIX for x in st])
    np.savez(os.path.join(OUT, "story_states.npz"), final=fin.astype(np.float16), mean=mean.astype(np.float16),
             readout=ro.astype(np.float16), keys=np.array(keys), texts=np.array(st))
    log("story states", fin.shape)
    # quick look at the primary readout at L_map: cos(mean-pooled emotion - baseline, place centroid - mu)
    C = hp[:, :NFIT, L].mean(1) - mu; C /= np.linalg.norm(C, axis=1, keepdims=True)
    kk = np.array(keys); base = mean[kk == "baseline", L].mean(0)
    for e in PR.EMOTIONS:
        v = mean[kk == e, L].mean(0) - base; c = C @ (v / np.linalg.norm(v)); o = np.argsort(-c)
        log(f"INSIDE {e:11s} top: " + ", ".join(f"{places[i]} {c[i]:+.3f}" for i in o[:5]) + " | bottom: " +
            ", ".join(f"{places[i]} {c[i]:+.3f}" for i in o[-3:]))
log("DONE")
