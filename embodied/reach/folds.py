"""r7 folds: every one of the 53 parts is held out exactly once; mirror twins are always held
out together. Fold 0 is r6's mirror-closed 'mc' split. Folds 1-4 each hold 2 arm pairs, 2 leg pairs and up to 3 singles
(fold 4: 2 arm, 2 leg and the cheek pair), so every fold keeps trained neighbours on every limb.
Note: folds 1-4 hold some of the 17 places the body map was fit on (head, chest, ...): the controller never trains on
them, but the map's own fit saw their place words. NEW36 marks the 36 parts outside that fit (a secondary subset)."""
PAIRS = {1: ["upper arm", "palm", "shin", "toes"], 2: ["forearm", "index finger", "thigh", "heel"],
         3: ["shoulder", "back of {} hand", "foot", "calf"], 4: ["wrist", "hand", "hip", "ankle", "cheek"],
         0: ["ear", "elbow", "knee", "thumb"]}
SINGLES = {0: ["navel", "back of head"], 1: ["forehead", "chest", "hips"], 2: ["nose", "belly", "chin"],
           3: ["mouth", "waist", "head"], 4: []}


def _side(p, s):
    return p.format(s) if "{}" in p else f"{s} {p}"


FOLDS = {k: [_side(p, s) for p in PAIRS[k] for s in ("left", "right")] + SINGLES[k] for k in range(5)}


def mirror(n):
    return n.replace("left", "\0").replace("right", "left").replace("\0", "right")


def group(n):
    """mirror-group id: the part name with its side removed"""
    return n.replace("left ", "").replace("right ", "").replace("left", "").replace("right", "")


def check(names, old17):
    allh = [n for k in range(5) for n in FOLDS[k]]
    assert sorted(allh) == sorted(names), (set(names) ^ set(allh))
    for k, h in FOLDS.items():
        for n in h:
            assert mirror(n) in h, (k, n)
    return {n: (n not in old17) for n in names}
