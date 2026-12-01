"""r6: train_r5 + --split mc (mirror-closed: both sides of every held-out pair held out, plus navel and
back of head), _shuf = a derangement (seed 1128, no part keeps its own numbers), arms q8b_room / q8b_rand (codes from
readout_alt.py: the same body-part sentences read through a room map / random directions), eval adds success at 10 cm.

Reach-to-named-body-part controller trained end to end through MJX's differentiable physics (bodyctl, 28 Nov).

python train.py --arm {q8b,q17b,q8b_shuf,q17b_shuf,onehot,gold} --out DIR [--codes DIR] [--minutes 60] [--batch 128]

Controller: an MLP (2 x 256, tanh) that, at every 20 ms control step, maps
    [task input, joint angles (41), joint speeds x 0.1 (41), both index-fingertip positions x 3 (6), time fraction]
to 41 joint torques (tanh -> motor control in [-1, 1], times each joint group's gear).
Task input by arm (the only difference between arms; same network otherwise, same data, same steps):
    q8b / q17b : Qwen3-8B / Qwen3-1.7B-Base body-map readout of a sentence naming the part (16 numbers, the line's
                 existing directions; readout.py). Training draws one of the 24 fit wordings per episode; eval uses the
                 8 test wordings.
    onehot     : one-hot of the part over all 53 parts (held-out slots exist but never get a gradient).
    gold       : the target's 3-D position in the torso frame at the rest pose (a geometry ceiling, not a control).
Loss (the only one): fingertip-to-target distance at every control step, summed over the 2 s episode (100 steps), mean
over the batch; distance = nearest allowed index fingertip (other hand for parts on an arm or hand) to the body-fixed
target point. Gradients: jax.grad through mjx.step (4 Newton iterations, 8 line-search, scan-based so reverse-mode works);
the state gradient is cut every W control steps (truncated backprop through time), parameters get the full sum.
Held out: 12 parts (parts.HELD) never trained and never in the map fit, and start poses drawn from a separate pool."""
import os, sys, json, time, argparse
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import numpy as np
ap = argparse.ArgumentParser()
ap.add_argument("--arm", required=True); ap.add_argument("--out", required=True); ap.add_argument("--codes", default="codes")
ap.add_argument("--minutes", type=float, default=60); ap.add_argument("--iters", type=int, default=100000)
ap.add_argument("--batch", type=int, default=128); ap.add_argument("--K", type=int, default=100); ap.add_argument("--sub", type=int, default=5)
ap.add_argument("--W", type=int, default=25); ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--clip", type=float, default=1.0)
ap.add_argument("--hidden", type=int, default=256); ap.add_argument("--eval_every", type=int, default=100); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--neval_pose", type=int, default=32); ap.add_argument("--condim", type=int, default=3, help="1: frictionless contacts (bench: 2.3x faster)")
ap.add_argument("--cosine", action="store_true", help="r5: lr = cosine from --lr to --lr_min_frac * lr over the train-minute budget")
ap.add_argument("--lr_min_frac", type=float, default=0.1)
ap.add_argument("--by_iters", action="store_true", help="r6: budget = --iters updates (r5 got 1250 in 150 train-min on its own card); cosine over iterations")
ap.add_argument("--split", default="mc", choices=["r5", "mc", "f0", "f1", "f2", "f3", "f4"], help="r7: fK = folds.FOLDS[K] held out (f0 == mc)")
ap.add_argument("--ls", type=int, default=8, help="solver line-search iterations"); ap.add_argument("--check", action="store_true", help="CPU shape/launch check: tiny sizes")
A = ap.parse_args(); os.makedirs(A.out, exist_ok=True)
import jax, jax.numpy as jnp, mujoco
from mujoco import mjx
import mujoco.mjx._src.solver as _S
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import parts as PT
if A.split == "mc":  # no held-out part has a trained mirror twin; none is in OLD17 (the body map's fit places)
    PT.HELD = ["left ear", "right ear", "left elbow", "right elbow", "left knee", "right knee", "left thumb", "right thumb", "navel", "back of head"]
    assert all(h in PT.NAMES and h not in PT.OLD17 for h in PT.HELD); PT.TRAIN = [n for n in PT.NAMES if n not in PT.HELD]
    for h in PT.HELD:
        m = h.replace("left", "\0").replace("right", "left").replace("\0", "right"); assert m == h or m in PT.HELD, (h, m)
if A.split.startswith("f"):  # r7: rotating folds; every part held out once over f0..f4, mirror twins together
    import folds as FO; FO.check(PT.NAMES, PT.OLD17)
    PT.HELD = list(FO.FOLDS[int(A.split[1])]); PT.TRAIN = [n for n in PT.NAMES if n not in PT.HELD]

LOG = open(os.path.join(A.out, "log.jsonl"), "a")
def log(**k):
    s = json.dumps(k, default=lambda x: np.asarray(x).tolist()); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()


# ---------------- model ----------------
M = PT.M; NS, LS = 4, A.ls
if A.condim != 3: M.geom_condim[:] = A.condim
M.opt.iterations, M.opt.ls_iterations = NS, LS
mx = mjx.put_model(M, impl="jax")
jax.lax.while_loop = lambda c, b, v: _S._while_loop_scan(c, b, v, NS)  # MJX's own fixed-count scan: reverse-mode differentiable
d_ref = mujoco.MjData(M); d_ref.qpos[:] = PT.Q0; mujoco.mj_forward(M, d_ref); dx0 = mjx.put_data(M, d_ref)
BID, LP, MASK = (jnp.asarray(x) for x in PT.table()); NP = len(PT.NAMES)
TIPS = jnp.array([PT.TIP["left"], PT.TIP["right"]]); TORSO = jnp.asarray(d_ref.xpos[M.body("torso").id], jnp.float32)
K, SUB, W = A.K, A.sub, A.W
TR_IDX = np.array([PT.NAMES.index(n) for n in PT.TRAIN]); HE_IDX = np.array([PT.NAMES.index(n) for n in PT.HELD])

# ---------------- task inputs ----------------
if A.arm in ("q8b", "q17b", "q8b_shuf", "q17b_shuf", "q8b_room", "q8b_rand", "q8b_city", "q8b_key", "q8b_chess"):
    base = A.arm.replace("_shuf", "")
    cz = np.load(os.path.join(A.codes, f"codes_{base}.npz")); assert list(cz["names"]) == PT.NAMES
    z = np.asarray(cz["z"])
    if A.arm.endswith("_shuf"):
        # null: the same codes, assigned to the wrong parts (fixed permutation), so the code distribution is
        # identical but the body-map geometry no longer says where anything is
        r_ = np.random.default_rng(1128); perm = r_.permutation(z.shape[0])
        while (perm == np.arange(len(perm))).any(): perm = r_.permutation(z.shape[0])  # r6: a derangement
        z = z[perm]; print("shuf derangement", perm.tolist(), flush=True)
    CODES = jnp.asarray(z); NFIT = int(cz["nfit"]); NWD = CODES.shape[1]  # [P, 32, 16]
elif A.arm == "onehot":
    CODES = jnp.asarray(np.repeat(np.eye(NP, dtype=np.float32)[:, None], 32, 1)); NFIT, NWD = 24, 32
elif A.arm == "gold":
    CODES = jnp.asarray(np.repeat(5 * PT.rest_xyz()[:, None], 32, 1)); NFIT, NWD = 24, 32
else: raise SystemExit("unknown arm " + A.arm)
DIN = CODES.shape[-1] + 2 * PT.NJ + 6 + 1


# ---------------- start poses: separate pools for training and evaluation ----------------
def pose_pool(seed, n):
    rng = np.random.default_rng(seed); d = mujoco.MjData(M); out = []
    while len(out) < n:
        q = PT.start_pose(rng); d.qpos[:] = q; d.qvel[:] = 0; mujoco.mj_forward(M, d)
        if d.ncon == 0 or min(d.contact[i].dist for i in range(d.ncon)) > -0.005: out.append(q)
    return np.array(out, np.float32)
TRAIN_POSES = pose_pool(1, 400 if A.check else 20000); EVAL_POSES = pose_pool(999, 64)


# ---------------- controller ----------------
def init_params(key, sizes):
    ps = []
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        key, k = jax.random.split(key); w = jax.random.normal(k, (a, b)) / np.sqrt(a)
        if i == len(sizes) - 2: w = w * 0.1
        ps.append((w, jnp.zeros(b)))
    return ps


def policy(ps, x):
    for w, b in ps[:-1]: x = jnp.tanh(x @ w + b)
    w, b = ps[-1]; return jnp.tanh(x @ w + b)


def tips(dx): return dx.site_xpos[TIPS]


def dist_all(dx):
    """[P]: every part's target to its own allowed fingertips (MASK [P, 2]). r5 eval-only fix: r4 scored every candidate
    with the episode target's mask, so the reaching fingertip was always 'nearest' to its own index finger (distance 0)."""
    T = dx.xpos[BID] + jnp.einsum("pij,pj->pi", dx.xmat[BID], LP)  # [P, 3]
    dd = jnp.sqrt(jnp.sum((tips(dx)[None] - T[:, None]) ** 2, -1) + 1e-10)  # [P, 2]
    return jnp.min(jnp.where(MASK > 0, dd, 10.0), -1)


def dist_one(dx, p):
    T = dx.xpos[BID[p]] + dx.xmat[BID[p]] @ LP[p]
    dd = jnp.sqrt(jnp.sum((tips(dx) - T) ** 2, -1) + 1e-10)
    return jnp.min(jnp.where(MASK[p] > 0, dd, 10.0))


@jax.checkpoint
def cstep(dx, a):
    dx = dx.replace(ctrl=a)
    return jax.lax.scan(lambda d, _: (mjx.step(mx, d), None), dx, None, length=SUB)[0]


def episode(ps, q0, code, p):
    dx = mjx.forward(mx, dx0.replace(qpos=q0, qvel=jnp.zeros_like(dx0.qvel), qacc_warmstart=jnp.zeros_like(dx0.qacc_warmstart),
                                     ctrl=jnp.zeros_like(dx0.ctrl)))

    def body(dx, k):
        if W:
            cut = (k > 0) & (k % W == 0)
            dx = jax.tree_util.tree_map(lambda a: jnp.where(cut, jax.lax.stop_gradient(a), a), dx)
        obs = jnp.concatenate([code, dx.qpos, jnp.clip(0.1 * dx.qvel, -5, 5), 3 * (tips(dx) - TORSO).reshape(-1), jnp.array([k / K])])
        dx = mjx.kinematics(mx, cstep(dx, policy(ps, obs)))  # positions of the state after the step (mjx.step leaves the pre-step ones)
        return dx, (dist_one(dx, p), dx.qpos)
    dxT, (d, qs) = jax.lax.scan(body, dx, jnp.arange(K))
    return d, qs, dist_all(dxT), tips(dxT)


def loss_fn(ps, q0, code, p):
    d = jax.vmap(episode, in_axes=(None, 0, 0, 0))(ps, q0, code, p)[0]  # [B, K]
    return jnp.mean(jnp.sum(d, 1)), d


VG = jax.jit(jax.value_and_grad(loss_fn, has_aux=True))


def ep_loss(ps, q0, code, p, s):
    d = episode(ps, q0, code, p)[0]; return jnp.sum(d) * s, d


VGE = jax.vmap(jax.value_and_grad(ep_loss, has_aux=True), in_axes=(None, 0, 0, 0, None))


@jax.jit
def VGM(ps, q0, code, p):
    """Per-episode masking (r3): each episode's loss is scaled by 1/B before the backward pass, so every cotangent is on
    exactly the scale VG (grad of the batch mean) uses (r2 left them 128x larger and they overflowed float32). Episodes
    whose loss or gradient is non-finite are dropped and the rest renormalised: equal to VG when every episode is finite."""
    B = q0.shape[0]
    (Le, d), ge = VGE(ps, q0, code, p, 1.0 / B)
    ok = jnp.isfinite(Le)
    for x in jax.tree_util.tree_leaves(ge): ok = ok & jnp.isfinite(x.reshape(x.shape[0], -1)).all(1)
    r = B / jnp.maximum(ok.sum(), 1)
    g = jax.tree_util.tree_map(lambda x: r * jnp.sum(jnp.where(ok.reshape((-1,) + (1,) * (x.ndim - 1)), x, 0.0), 0), ge)
    return (r * jnp.sum(jnp.where(ok, Le, 0.0)), d, ok), g
EV = jax.jit(jax.vmap(episode, in_axes=(None, 0, 0, 0)))


def adam_init(ps): z = jax.tree_util.tree_map(jnp.zeros_like, ps); return dict(m=z, v=z, t=jnp.zeros((), jnp.int32))


@jax.jit
def adam_step(ps, st, g, lr):
    gn = jnp.sqrt(sum(jnp.sum(x ** 2) for x in jax.tree_util.tree_leaves(g))); g = jax.tree_util.tree_map(lambda x: x * jnp.minimum(1.0, A.clip / (gn + 1e-12)), g)
    t = st["t"] + 1; m = jax.tree_util.tree_map(lambda a, b: 0.9 * a + 0.1 * b, st["m"], g); v = jax.tree_util.tree_map(lambda a, b: 0.999 * a + 0.001 * b * b, st["v"], g)
    ps = jax.tree_util.tree_map(lambda p, a, b: p - lr * (a / (1 - 0.9 ** t)) / (jnp.sqrt(b / (1 - 0.999 ** t)) + 1e-8), ps, m, v)
    return ps, dict(m=m, v=v, t=t), gn


# ---------------- evaluation sets (fixed; poses from the eval pool, test wordings) ----------------
def eval_set(idx, nposes):
    P_, Q_, C_ = [], [], []
    for j, p in enumerate(idx):
        for k in range(nposes):
            P_.append(p); Q_.append(EVAL_POSES[k]); C_.append(CODES[p, NFIT + (j + k) % (NWD - NFIT)])
    return jnp.array(P_), jnp.asarray(np.array(Q_)), jnp.stack(C_)
NEP = 2 if A.check else A.neval_pose
EVALS = dict(held=eval_set(HE_IDX, NEP), seen=eval_set(TR_IDX, max(1, NEP // 4)))


def run_eval(ps, it, save_traj=False):
    res = {}
    for nm, (p, q, c) in EVALS.items():
        outs = [EV(ps, q[i:i + 128], c[i:i + 128], p[i:i + 128]) for i in range(0, len(p), 128)]
        d, qs, dall, tp = (np.concatenate([np.asarray(o[j]) for o in outs]) for j in range(4))
        fin = d[:, -1]; ok = fin < 0.05; ok10 = fin < 0.10
        # where did the hand end? nearest target among all 53 parts, and among held-out vs trained parts
        near = dall.argmin(1); pn = np.asarray(p)
        res[nm] = dict(success=float(ok.mean()), success10=float(ok10.mean()), mean_cm=float(100 * fin.mean()), median_cm=float(100 * np.median(fin)),
                       nearest_is_target=float((near == pn).mean()),
                       per_part={PT.NAMES[i]: dict(success=float(ok[pn == i].mean()), success10=float(ok10[pn == i].mean()), mean_cm=float(100 * fin[pn == i].mean())) for i in np.unique(pn)})
        if save_traj: np.savez(os.path.join(A.out, f"eval_{nm}.npz"), part=pn, dist=d, qpos=qs.astype(np.float32), dall=dall, tip=tp, q0=np.asarray(q))
    log(it=it, eval={k: {kk: vv for kk, vv in v.items() if kk != "per_part"} for k, v in res.items()})
    return res


# ---------------- training ----------------
key = jax.random.PRNGKey(A.seed); DEV = jax.devices()[0]
ps = jax.device_put(init_params(key, [DIN, A.hidden, A.hidden, PT.NJ]), DEV); st = jax.device_put(adam_init(ps), DEV)  # committed, like adam_step's outputs (else a 2nd compile)
log(held=PT.HELD, start=dict(vars(A)), din=DIN, nparts=NP, ntrain=len(TR_IDX), nheld=len(HE_IDX), devices=str(jax.devices()), jax=jax.__version__,
    mujoco=mujoco.__version__, train_poses=len(TRAIN_POSES), eval_poses=len(EVAL_POSES), contact_slots=int(dx0._impl.contact.dist.shape[0]))
rng = np.random.default_rng(A.seed + 12345); t_train = 0.0; nskip = 0; nmask = 0; allm = 0; it = 0; res = None; it0 = 0
CK = os.path.join(A.out, "ckpt.pkl")
if os.path.exists(CK):  # resume after a preemption: params, Adam state, iteration, train clock, data RNG
    import pickle; c = pickle.load(open(CK, "rb"))
    ps = jax.device_put(jax.tree_util.tree_map(jnp.asarray, c["ps"]), DEV); st = jax.device_put(jax.tree_util.tree_map(jnp.asarray, c["st"]), DEV)
    it0, t_train, nskip, rng = c["it"], c["t_train"], c["nskip"], c["rng"]; nmask = c.get("nmask", 0); log(resumed=dict(it=it0, train_min=round(t_train / 60, 2)))
B = 2 if A.check else A.batch
for it in range(it0 + 1, A.iters + 1):
    p = rng.choice(TR_IDX, B); q0 = TRAIN_POSES[rng.integers(len(TRAIN_POSES), size=B)]; w = rng.integers(NFIT, size=B)
    code = CODES[jnp.asarray(p), jnp.asarray(w)]
    t0 = time.time()
    (L, d, ok), g = VGM(ps, jnp.asarray(q0), code, jnp.asarray(p)); ok = np.asarray(ok); nm = int((~ok).sum()); nmask += nm
    if nm: log(it=it, masked=nm, masked_parts=[PT.NAMES[int(i)] for i in p[~ok]])
    if nm == len(ok): L = float("nan")
    allm = allm + 1 if nm == len(ok) else 0
    if allm >= 3:  # r4: a process whose compiled gradient is non-finite for every episode; exit so the runner restarts it
        log(abort=dict(it=it, reason="all episodes masked 3 iterations running", exit=42)); sys.exit(42)
    fin = np.where(ok, np.asarray(d[:, -1]), np.nan)
    lr = A.lr
    frac = (it - 1) / A.iters if A.by_iters else t_train / (60 * A.minutes)
    if A.cosine: lr = A.lr * (A.lr_min_frac + (1 - A.lr_min_frac) * 0.5 * (1 + np.cos(np.pi * min(1.0, frac))))
    if not np.isfinite(float(L)) or not all(bool(jnp.isfinite(x).all()) for x in jax.tree_util.tree_leaves(g)): nskip += 1; gn = float("nan")
    else: ps, st, gn = adam_step(ps, st, g, lr); gn = float(gn)
    jax.block_until_ready(ps); dt = time.time() - t0
    if it > it0 + 1: t_train += dt  # first iteration is mostly compile
    if it <= 3 or it % 10 == 0:
        log(it=it, loss=float(L), final_cm=float(100 * np.nanmean(fin)), train_success=float(np.nanmean(fin < 0.05)), gnorm=gn, lr=float(lr), s=round(dt, 3),
            train_min=round(t_train / 60, 2), skipped=nskip, masked_total=nmask)
    done = (it >= A.iters if A.by_iters else t_train > 60 * A.minutes) or (A.check and it >= 4)
    if it % A.eval_every == 0 or done:
        res = run_eval(ps, it, save_traj=done)
        np.savez(os.path.join(A.out, "params.npz"), *[x for wb in ps for x in wb])
        import pickle; tmp = CK + ".tmp"
        pickle.dump(dict(ps=jax.tree_util.tree_map(np.asarray, ps), st=jax.tree_util.tree_map(np.asarray, st), it=it, t_train=t_train, nskip=nskip, nmask=nmask, rng=rng), open(tmp, "wb")); os.replace(tmp, CK)
    if done: break
json.dump(dict(arm=A.arm, iters=it, train_minutes=t_train / 60, skipped=nskip, masked_total=nmask, eval=res), open(os.path.join(A.out, "final.json"), "w"), indent=1)
log(done=True, iters=it, train_minutes=t_train / 60)
