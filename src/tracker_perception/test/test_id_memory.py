"""Track ID persistence (id_memory.py) on synthetic scenes: people are drawn as coloured figures, the
tracker gets their boxes as detections (none while hidden), exactly as perception_node runs it.

Each scenario is run with the ID memory and without it (plain ByteTrack, as before): the scenario
counts how many different IDs each person had. With the memory every person must keep one ID, and a
different person must never get someone else's ID.
"""
import numpy as np
import pytest

from tracker_perception.byte_tracker import ByteTracker
from tracker_perception.detector import Detections
from tracker_perception.id_memory import IdMemory

W, H, FPS = 1280, 720, 10.0
SHIRTS = {"red": (40, 40, 200), "blue": (200, 60, 30), "green": (40, 170, 40), "yellow": (30, 210, 220),
          "white": (235, 235, 235), "purple": (150, 40, 130)}
TROUSERS = {"dark": (40, 30, 30), "jeans": (140, 80, 40), "khaki": (110, 170, 190), "grey": (130, 130, 130)}


class Person:
    def __init__(self, name, shirt, trousers, path, visible=lambda t: True, h=160):
        self.name, self.shirt, self.trousers = name, SHIRTS[shirt], TROUSERS[trousers]
        self.path, self.visible, self.h = path, visible, h

    def box(self, t):
        x, y = self.path(t)
        w = self.h * 0.38
        return [x - w / 2, y - self.h, x + w / 2, y]


def draw(people, t, rng):
    img = np.full((H, W, 3), (95, 120, 100), np.uint8)
    img[:] += rng.integers(0, 12, (H, W, 1), dtype=np.uint8)            # some texture / noise
    for p in people:
        if not p.visible(t):
            continue
        x1, y1, x2, y2 = (int(round(v)) for v in p.box(t))
        x1, x2 = max(0, x1), min(W, x2)
        if x2 - x1 < 3:
            continue
        hh = y2 - y1
        img[y1:y1 + int(0.15 * hh), x1 + (x2 - x1) // 3:x2 - (x2 - x1) // 3] = (150, 170, 210)     # head
        img[y1 + int(0.15 * hh):y1 + int(0.55 * hh), x1:x2] = p.shirt
        img[y1 + int(0.55 * hh):y2, x1:x2] = p.trousers
    return img


def run(people, seconds, memory=True, occluder=None, jitter=2.0, seed=1):
    rng = np.random.default_rng(seed)
    mem = IdMemory() if memory else None
    trk = ByteTracker(high_thresh=0.35, new_track_thresh=0.40, min_hits=2, max_lost=45, id_memory=mem)
    ids = {p.name: [] for p in people}
    owner = {}                                     # track id -> set of people it was given to
    for k in range(int(seconds * FPS)):
        t = k / FPS
        frame = draw(people, t, rng)
        boxes, names = [], []
        for p in people:
            if not p.visible(t):
                continue
            b = np.array(p.box(t))
            if min(b[2], W) - max(b[0], 0) < 0.4 * (b[2] - b[0]):
                continue                                           # mostly outside the picture: not detected
            if occluder and occluder[0] < (b[0] + b[2]) / 2 < occluder[1]:
                continue                                           # behind the tree: no detection
            b = np.clip(b + rng.normal(0, jitter, 4), [0, 0, 0, 0], [W, H, W, H])
            boxes.append(b), names.append(p.name)
        d = Detections(np.array(boxes, np.float32).reshape(-1, 4), np.full(len(boxes), 0.85, np.float32),
                       np.zeros(len(boxes), np.int32))
        out = trk.update(d, None, frame=frame, now=t)
        for tr in out:
            if tr.state != 1:
                continue
            # which person is this track on? (nearest box centre)
            c = (tr.box[:2] + tr.box[2:]) / 2
            best = min(((np.hypot(*(c - (np.array(b[:2]) + b[2:]) / 2)), n) for b, n in zip(boxes, names)),
                       default=(1e9, None))
            if best[0] < 40:
                if not ids[best[1]] or ids[best[1]][-1] != tr.id:
                    ids[best[1]].append(tr.id)
                owner.setdefault(tr.id, set()).add(best[1])
    return ids, owner, mem


def distinct(ids):
    return {n: len(set(v)) for n, v in ids.items()}


def walk(x0, y, vx, t0=0.0):
    return lambda t: (x0 + vx * (t - t0), y)


# ------------------------------------------------------------ scenarios

def test_long_occlusion_keeps_id():
    """Walks behind a tree for ~6 s (longer than ByteTrack's 45-frame coast)."""
    a = Person("A", "red", "jeans", walk(150, 600, 30))
    b = Person("B", "blue", "khaki", walk(1100, 450, -15))
    tree = (420, 600)                                  # A is hidden from x=420 to 600: t = 9..15 s
    ids, owner, mem = run([a, b], 20, occluder=tree)
    assert distinct(ids)["A"] == 1, ids
    assert distinct(ids)["B"] == 1, ids
    assert all(len(v) == 1 for v in owner.values()), owner
    base, _, _ = run([a, b], 20, memory=False, occluder=tree)
    assert distinct(base)["A"] > 1                     # plain ByteTrack: a new ID after the tree


def test_reentry_at_same_edge_keeps_id():
    """Leaves the picture on the right, comes back 4 s later at the same edge."""
    def path(t):
        x = 1000 + 80 * t if t < 5 else 1400 - 80 * (t - 5)
        return (x, 560)
    a = Person("A", "green", "dark", path)
    c = Person("C", "white", "grey", walk(200, 500, 10))
    ids, owner, _ = run([a, c], 14)
    assert distinct(ids)["A"] == 1, ids
    assert all(len(v) == 1 for v in owner.values()), owner


def test_turns_back_while_hidden():
    """Hidden, then reappears away from where the Kalman filter expected (walked back)."""
    def path(t):
        return (300 + 40 * t, 600) if t < 4 else (460 - 25 * (t - 4), 600)
    a = Person("A", "yellow", "jeans", path, visible=lambda t: not 4 <= t < 9)
    ids, owner, _ = run([a], 13)
    assert distinct(ids)["A"] == 1, ids


def test_crossing_people_no_swap():
    """Two people cross while one of them is hidden by the tree: no ID swap."""
    a = Person("A", "red", "dark", walk(200, 600, 60))
    b = Person("B", "blue", "khaki", walk(1000, 590, -60))
    ids, owner, _ = run([a, b], 13, occluder=(560, 720))
    assert distinct(ids) == {"A": 1, "B": 1}, ids
    assert all(len(v) == 1 for v in owner.values()), owner


def test_different_person_gets_new_id():
    """A leaves; someone else (different clothes) appears where A vanished: never A's ID."""
    a = Person("A", "red", "jeans", walk(500, 600, 20), visible=lambda t: t < 3)
    d = Person("D", "green", "khaki", walk(560, 600, 20, 5), visible=lambda t: t >= 5)
    ids, owner, _ = run([a, d], 9)
    assert set(ids["A"]).isdisjoint(ids["D"]), ids


def test_lookalikes_are_not_guessed():
    """Two people dressed alike vanish together (longer than ByteTrack's coast): the one who returns,
    between their places, gets a new ID rather than a guess."""
    a = Person("A", "purple", "dark", walk(400, 600, 0), visible=lambda t: t < 3)
    b = Person("B", "purple", "dark", walk(520, 600, 0), visible=lambda t: t < 3)
    r = Person("R", "purple", "dark", walk(460, 600, 0), visible=lambda t: t >= 8)
    ids, owner, _ = run([a, b, r], 11)
    assert set(ids["R"]).isdisjoint(set(ids["A"]) | set(ids["B"])), ids


def test_memory_expires():
    a = Person("A", "red", "jeans", walk(500, 600, 0), visible=lambda t: t < 2 or t >= 14)
    ids, _, mem = run([a], 16)
    assert distinct(ids)["A"] == 2                       # gone 12 s > id_memory_s (10): a new ID


def test_memory_off_is_plain_bytetrack():
    a = Person("A", "red", "jeans", walk(150, 600, 30))
    ids_off, _, mem = run([a], 5, memory=False)
    assert mem is None and distinct(ids_off)["A"] == 1


@pytest.mark.parametrize("seed", [2, 3, 4])
def test_crowd_with_occlusions(seed):
    """Five people, walking both ways, a tree in the middle, one leaves and returns."""
    def back_and_forth(x0, y, v, turn):
        return lambda t: (x0 + v * t, y) if t < turn else (x0 + v * turn - v * (t - turn), y)
    people = [Person("A", "red", "jeans", walk(100, 650, 45)),
              Person("B", "blue", "khaki", walk(1200, 560, -40)),
              Person("C", "green", "dark", back_and_forth(300, 470, 30, 8), h=120),
              Person("D", "yellow", "grey", walk(900, 700, -25), h=180),
              Person("E", "white", "dark", lambda t: (1150 + 60 * t, 520) if t < 4 else (1390 - 60 * (t - 4), 520))]
    ids, owner, mem = run(people, 16, occluder=(600, 700), seed=seed)
    assert all(n == 1 for n in distinct(ids).values()), ids
    assert all(len(v) == 1 for v in owner.values()), owner
