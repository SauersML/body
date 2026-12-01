"""Body parts, reach targets and the torque-driven humanoid for the MJX end-to-end controller (bodyctl line, 28 Nov).

Model: sim/hum.py's humanoid, with
  - the torso fixed to the world (its free joint removed; every reach episode in the line welded it, "mount" mode),
  - the far-away ball, pedestal and probe removed (never near the body in reach; they NaN in MJX, PLAN_mjx),
  - every hinge joint driven by a torque motor (gear = the joint group's maximum torque, control in [-1, 1]).
Parts: the line's 17 places (target = the canonical, most reachable taxel, sim/canon_scores.json) plus 36 new named
parts defined geometrically on the same geoms. A target is a body-fixed point on the skin; it moves with the body.
Allowed fingertips: the index tip of the other hand for parts on an arm or hand, either hand otherwise.
Held out (never trained, never in the map fit): 12 of the new parts, each with its mirror twin and neighbours trained.
"""
import os, sys, re, json
import numpy as np, mujoco
HERE = os.path.dirname(os.path.abspath(__file__)); SIM = os.path.join(HERE, "..", "body3d")
sys.path.insert(0, SIM)
import hum as H  # noqa: E402

OLD17 = list(H.PARTS)  # head ... right foot; waist is worded "lower back" (mapfit.PLACE_WORD)
WORD17 = {p: ("lower back" if p == "waist" else p) for p in OLD17}

# gear (N m) per joint group; torso fixed, so the abdomen joints carry the pelvis and legs
GEAR = dict(abdomen=150, neck=15, shoulder=60, elbow=40, wrist=8, index=0.6, middle=0.6, thumb=0.6, hip=150, knee=120, ankle=40)


def build_model():
    xml = H.XML
    xml = xml.replace('<freejoint name="root"/>', "")
    xml = re.sub(r'<body name="probe".*?</body>\s*<body name="ball".*?</body>\s*<body name="pedestal".*?</body>', "", xml, flags=re.S)
    xml = re.sub(r"<equality>.*?</equality>", "", xml, flags=re.S)
    m0 = mujoco.MjModel.from_xml_string(xml.replace("__ACT__", ""))
    acts = []
    for j in range(m0.njnt):
        n = m0.joint(j).name
        g = GEAR[n.split("_")[0].rstrip("12")]
        acts.append(f'<motor name="{n}" joint="{n}" gear="{g}" ctrlrange="-1 1" ctrllimited="true"/>')
    # contact pruning (MJX allocates every candidate pair every step, so pairs cost time even when apart):
    #  - only the index finger and palm of each hand collide (middle finger and thumb segments pass through);
    #  - no contacts inside a hand, palm vs palm, or trunk vs pelvis (the spine);
    #  - the floor touches only feet and shins (the torso is fixed 1.28 m up; nothing else reaches it).
    ex = []
    for s in ("left", "right"):
        hb = [f"hand_{s}", f"index1_{s}", f"index2_{s}", f"middle1_{s}", f"middle2_{s}", f"thumb1_{s}", f"thumb2_{s}"]
        ex += [(a, b) for i, a in enumerate(hb) for b in hb[i + 1:]]
    ex += [("hand_left", "hand_right"), ("torso", "pelvis")]
    xml = xml.replace("<actuator>", "<contact>" + "".join(f'<exclude body1="{a}" body2="{b}"/>' for a, b in ex) + "</contact>\n  <actuator>")
    m = mujoco.MjModel.from_xml_string(xml.replace("__ACT__", "\n".join(acts)))
    for g in range(m.ngeom):
        n = m.geom(g).name
        if n.startswith(("middle", "thumb")): m.geom_contype[g] = 0; m.geom_conaffinity[g] = 0
        elif n == "floor": m.geom_contype[g] = 2; m.geom_conaffinity[g] = 2
        elif n.startswith(("foot", "shin")): m.geom_contype[g] = 3; m.geom_conaffinity[g] = 3
        else: m.geom_contype[g] = 1; m.geom_conaffinity[g] = 1
    assert m.nq == m.nv == m.nu == H.NJ == 41, (m.nq, m.nv, m.nu)
    assert [m.joint(j).name for j in range(m.njnt)] == list(H.JN)
    return m


M = build_model()
NJ = M.nu
TIP = {s: M.site(f"tip_{s}").id for s in ("left", "right")}


def _old17_targets():
    """(body name, local point, local normal) of each old place's canonical taxel, from the original model."""
    import env as E
    sc = json.load(open(os.path.join(SIM, "canon_scores.json")))
    out = {}
    for p, name in enumerate(OLD17):
        d = sc[str(p)]; ti = int(max(d, key=d.get))
        b, lp, ln = E.taxel_body_local(ti)
        out[name] = (H.M.body(b).name, np.array(lp, float), np.array(ln, float))
    return out


def _geom_local(m, gname):
    """geom frame in its body frame: pos, rotation."""
    g = m.geom(gname).id; R = np.zeros(9); mujoco.mju_quat2Mat(R, m.geom_quat[g]); return m.geom_bodyid[g], m.geom_pos[g].copy(), R.reshape(3, 3), m.geom_size[g].copy()


def _cap_end(m, gname, sign=+1):
    """end cap tip of a capsule (sign +1: the 'to' end of its fromto, -1: the 'from' end), in the body frame."""
    b, p, R, sz = _geom_local(m, gname); ax = -R[:, 2]  # MuJoCo's fromto geom z axis points from 'to' toward 'from' (checked)
    return m.body(b).name, p + ax * sign * (sz[1] + sz[0]), ax * sign


def _foot_end(m, s, sign):
    """toes (+1) or heel (-1): midpoint of the two foot capsules' end caps."""
    a = _cap_end(m, f"foot1_{s}", sign); b = _cap_end(m, f"foot2_{s}", sign); n = a[2] + b[2]
    return a[0], (a[1] + b[1]) / 2, n / np.linalg.norm(n)


def _sphere(m, gname, v):
    b, p, R, sz = _geom_local(m, gname); v = np.array(v, float); v /= np.linalg.norm(v)
    return m.body(b).name, p + v * sz[0], v


def _cap_side(m, gname, frac, v):
    """point on a capsule's side: frac in [0, 1] along from->to, outward direction v (projected off the axis)."""
    b, p, R, sz = _geom_local(m, gname); ax = -R[:, 2]; v = np.array(v, float); v = v - ax * (v @ ax); v /= np.linalg.norm(v)
    return m.body(b).name, p + ax * (2 * frac - 1) * sz[1] + v * sz[0], v


def _box_face(m, gname, v):
    b, p, R, sz = _geom_local(m, gname); v = np.array(v, float); v /= np.linalg.norm(v)
    loc = R.T @ v; k = int(np.argmax(np.abs(loc))); f = np.zeros(3); f[k] = np.sign(loc[k]) * sz[k]
    return m.body(b).name, p + R @ f, R @ (np.sign(loc[k]) * np.eye(3)[k])


def _new_targets(m):
    T = {}
    T["forehead"] = _sphere(m, "head", (0.75, 0, 0.66)); T["nose"] = _sphere(m, "head", (1, 0, 0.05))
    T["mouth"] = _sphere(m, "head", (0.96, 0, -0.28)); T["chin"] = _sphere(m, "head", (0.6, 0, -0.8))
    T["back of head"] = _sphere(m, "head", (-1, 0, 0.1))
    for s, sg in (("left", 1), ("right", -1)):
        T[f"{s} ear"] = _sphere(m, "head", (0, sg, 0.05)); T[f"{s} cheek"] = _sphere(m, "head", (0.75, sg * 0.6, -0.25))
        T[f"{s} hip"] = _cap_end(m, "butt", sg)  # butt capsule's fromto runs -y -> +y
        T[f"{s} shoulder"] = _cap_end(m, f"upper_arm_{s}", -1)  # upper arm runs top -> bottom
        T[f"{s} elbow"] = _cap_side(m, f"forearm_{s}", 0.0, (-1, sg * 0.3, 0))
        T[f"{s} wrist"] = _cap_side(m, f"forearm_{s}", 1.0, (0, sg, 0))
        T[f"{s} palm"] = _box_face(m, f"palm_{s}", (0, -sg, 0)); T[f"back of {s} hand"] = _box_face(m, f"palm_{s}", (0, sg, 0))
        T[f"{s} thumb"] = _cap_end(m, f"thumb2_{s}", +1); T[f"{s} index finger"] = _cap_end(m, f"index2_{s}", +1)
        T[f"{s} knee"] = _cap_side(m, f"shin_{s}", 0.0, (1, 0, 0)); T[f"{s} calf"] = _cap_side(m, f"shin_{s}", 0.4, (-1, 0, 0))
        T[f"{s} ankle"] = _cap_side(m, f"shin_{s}", 1.0, (0, sg, 0))
        T[f"{s} toes"] = _foot_end(m, s, +1); T[f"{s} heel"] = _foot_end(m, s, -1)
    T["navel"] = _cap_side(m, "waist_lower", 0.5, (1, 0, 0))
    return T


TGT = dict(_old17_targets()); TGT.update(_new_targets(M))
# the line words 'waist' as "lower back" (mapfit.PLACE_WORD) but its canonical taxel is on the front of the lower waist;
# here the target follows the word: the back of the lower waist
TGT["waist"] = _cap_side(M, "waist_lower", 0.5, (-1, 0, 0))
NAMES = list(TGT)  # 17 old, then new
WORDS = {n: WORD17.get(n, n) for n in NAMES}
HELD = ["back of head", "left ear", "right cheek", "navel", "right hip", "left elbow", "right wrist", "left thumb", "right shoulder",
        "right knee", "left ankle", "left heel"]
assert all(h in NAMES and h not in OLD17 for h in HELD)
TRAIN = [n for n in NAMES if n not in HELD]


def allowed(name):
    """which fingertips may touch the part: not the hand of the same arm."""
    for s, o in (("left", "right"), ("right", "left")):
        if name.startswith(s) or name.startswith(f"back of {s}"):
            if any(w in name for w in ("arm", "hand", "elbow", "wrist", "palm", "thumb", "finger", "shoulder")): return (o,)
    return ("left", "right")


def table():
    """arrays for JAX: body id, local point, allowed-tip mask [P, 2] (left, right)."""
    bid = np.array([M.body(TGT[n][0]).id for n in NAMES]); lp = np.stack([TGT[n][1] for n in NAMES]).astype(np.float32)
    mask = np.array([[s in allowed(n) for s in ("left", "right")] for n in NAMES], np.float32)
    return bid, lp, mask


Q0 = np.zeros(NJ)
_JID = {n: i for i, n in enumerate(H.JN)}
for s in ("left", "right"):
    Q0[_JID[f"shoulder_x_{s}"]] = 0.15; Q0[_JID[f"shoulder_y_{s}"]] = -0.3; Q0[_JID[f"elbow_{s}"]] = -0.9
    for n in ("index1", "index2", "middle1", "middle2", "thumb1"): Q0[_JID[f"{n}_{s}"]] = 0.3
ARMJ = [i for i, n in enumerate(H.JN) if n.split("_")[0] in ("shoulder", "elbow", "wrist")]
LEGJ = [i for i, n in enumerate(H.JN) if n.split("_")[0] in ("hip", "knee", "ankle")]
TRUNKJ = [i for i, n in enumerate(H.JN) if n.split("_")[0] in ("abdomen", "neck")]
JR = np.array([M.jnt_range[j] for j in range(M.njnt)])


def start_pose(rng):
    """arm joints Q0 + N(0, .35) (the line's start-pose spread), legs N(0, .15), trunk and neck N(0, .1); clipped to limits."""
    q = Q0.copy()
    q[ARMJ] += rng.normal(0, 0.35, len(ARMJ)); q[LEGJ] += rng.normal(0, 0.15, len(LEGJ)); q[TRUNKJ] += rng.normal(0, 0.1, len(TRUNKJ))
    return np.clip(q, JR[:, 0] + 1e-3, JR[:, 1] - 1e-3)


def rest_xyz():
    """target positions at Q0, in the (fixed) torso frame = world minus torso position."""
    d = mujoco.MjData(M); d.qpos[:] = Q0; mujoco.mj_kinematics(M, d)
    bid, lp, _ = table(); P = d.xpos[bid] + np.einsum("nij,nj->ni", d.xmat[bid].reshape(-1, 3, 3), lp)
    return (P - d.xpos[M.body("torso").id]).astype(np.float32)


if __name__ == "__main__":
    P = rest_xyz()
    for n, p in zip(NAMES, P): print(f"{n:22s} {TGT[n][0]:14s} {np.round(p, 3)} {allowed(n)} {'HELD' if n in HELD else ''}")
    print(len(NAMES), "parts;", len(TRAIN), "train;", len(HELD), "held")
    # nearest trained part to each held-out part (location prior for the held-out test)
    for h in HELD:
        i = NAMES.index(h); dd = [(np.linalg.norm(P[i] - P[NAMES.index(t)]), t) for t in TRAIN]; print(h, "nearest trained:", min(dd))


def write_json(path=os.path.join(HERE, "parts.json")):
    json.dump(dict(names=NAMES, words=WORDS, held=HELD, train=TRAIN, allowed={n: list(allowed(n)) for n in NAMES}), open(path, "w"), indent=1)
