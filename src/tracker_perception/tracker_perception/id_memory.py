"""Track ID memory: a person who disappears (occlusion, leaving the picture, a missed detection run) and
comes back gets their old ID again instead of a new one.

ByteTracker keeps a lost track alive for `max_lost` frames and revives it only by box overlap with its
Kalman prediction, so a longer occlusion, or a person reappearing away from the predicted box, used to
get a new ID. Here every confirmed track carries an appearance model (torso / legs colour, the same one
the target lock uses), learnt only while the person overlaps nobody. When the tracker confirms a NEW
track, it is compared with the people lost in the last `memory_s` seconds:

  * same class, never seen at the same time as the new track (two people in view are two people),
  * appearance distance <= `max_app_dist` (Bhattacharyya, 0 = identical),
  * size within x0.5..x2 of the last box,
  * position: within a gate around where the person was heading (last centre + damped velocity x time
    lost), widening with time lost; re-entry at the same picture edge is allowed for the whole memory,
  * the best candidate must beat the second best by `min_margin` (ambiguous -> new ID, never a swap).

The match takes the old ID (and the lost track, if still coasting, is dropped). Only when nothing
matches is a new ID kept. Camera motion (the drone moving) is applied to the remembered boxes too.
All numbers are parameters (perception node: id_memory_s, id_appearance_max, id_gate_base,
id_gate_growth, id_min_margin, id_edge_margin).
"""
import numpy as np

from tracker_perception.appearance import AppearanceModel, descriptor

TRACKED = 1


def _centre(b):
    return np.array([(b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0])


def _warp_box(box, A):
    pts = np.array([[box[0], box[1], 1.0], [box[2], box[3], 1.0]]) @ np.asarray(A, float).T
    return np.array([pts[0, 0], pts[0, 1], pts[1, 0], pts[1, 1]])


class Remembered:
    __slots__ = ("id", "cls", "app", "box", "vel", "t_lost", "seen_with", "edge")

    def __init__(self, track, now, frame_size, edge_margin):
        self.id, self.cls = track.id, track.cls
        self.app = track.app
        self.box = np.array(track.last_obs_box if track.last_obs_box is not None else track.box, float)
        self.vel = np.array(track.vel_px_s, float)
        self.t_lost = track.last_obs_t if track.last_obs_t is not None else now
        self.seen_with = set(track.seen_with)
        self.edge = _edge_of(self.box, frame_size, edge_margin)


def _edge_of(box, frame_size, margin):
    if frame_size is None:
        return None
    W, H = frame_size
    m = margin * max(W, H)
    if box[0] < m:
        return "left"
    if box[2] > W - m:
        return "right"
    if box[1] < m:
        return "top"
    if box[3] > H - m:
        return "bottom"
    return None


class IdMemory:
    def __init__(self, memory_s=10.0, max_app_dist=0.30, gate_base=0.10, gate_growth=0.10, min_margin=0.05,
                 edge_margin=0.06, max_speed=0.6, revival_slack=0.10):
        self.memory_s = memory_s
        self.max_app_dist = max_app_dist
        self.gate_base, self.gate_growth = gate_base, gate_growth
        self.min_margin = min_margin
        self.edge_margin = edge_margin
        self.max_speed = max_speed              # [picture diagonals / s] cap on the remembered velocity
        self.revival_slack = revival_slack      # overlap revivals (position already agrees): a looser colour gate
        self.gallery = {}                       # id -> Remembered (tracks the tracker has dropped)
        self.frame_size = None
        self.recalls = 0                        # statistics, for logs and tests
        self.debug = []

    # ------------------------------------------------------------ per frame, from ByteTracker
    def observe(self, tracks, frame, now, camera_motion=None):
        """Learn appearance / motion of the tracked people; age and warp the gallery."""
        if frame is not None:
            self.frame_size = (frame.shape[1], frame.shape[0])
        if camera_motion is not None:
            for r in self.gallery.values():
                r.box = _warp_box(r.box, camera_motion)
        for rid in [k for k, r in self.gallery.items() if now - r.t_lost > self.memory_s]:
            del self.gallery[rid]
        live = [t for t in tracks if t.state == TRACKED]
        for t in live:
            _ensure(t)
            t.seen_with.update(o.id for o in live if o is not t and o.cls == t.cls)
            c = _centre(t.box)
            if t.last_obs_t is not None and now > t.last_obs_t:
                v = (c - _centre(t.last_obs_box)) / (now - t.last_obs_t)
                t.vel_px_s = 0.7 * np.asarray(t.vel_px_s) + 0.3 * v
            t.last_obs_box, t.last_obs_t = np.array(t.box, float), now
            if frame is not None and _isolated(t, live):
                t.app.update(descriptor(frame, t.box))

    def accept_revival(self, track, box, frame, now, after_s=0.5):
        """ByteTrack wants to revive a LOST track with this box (overlap with its prediction). After a
        short dropout that is trusted; after `after_s` the box must also look like the person."""
        _ensure(track)
        if frame is None or track.last_obs_t is None or now - track.last_obs_t <= after_s \
                or track.app.mean is None:
            return True
        return track.app.distance(descriptor(frame, box)) <= self.max_app_dist + self.revival_slack

    def forget(self, track, now):
        """The tracker dropped a confirmed track: remember it for memory_s."""
        _ensure(track)
        if track.app.mean is not None:
            self.gallery[track.id] = Remembered(track, now, self.frame_size, self.edge_margin)

    def recall(self, new, frame, now, coasting=(), visible=()):
        """A track was just confirmed. Returns the ID it should have: an old one if it is a returning
        person, else its own. `coasting`: confirmed tracks currently LOST (candidates too). `visible`:
        tracks in view now (their IDs cannot be this person)."""
        _ensure(new)
        if frame is None:
            return new.id
        d = descriptor(frame, new.box)
        if d is None:
            return new.id
        new.app.update(d)
        visible_ids = {t.id for t in visible if t is not new}
        cands = list(self.gallery.values())
        for t in coasting:
            _ensure(t)
            if t.app.mean is not None and t is not new:
                cands.append(Remembered(t, now, self.frame_size, self.edge_margin))
        diag = float(np.hypot(*self.frame_size)) if self.frame_size else 1000.0
        nb, nc = new.box, _centre(new.box)
        new_edge = _edge_of(nb, self.frame_size, self.edge_margin)
        scored = []
        self.debug = []
        for r in cands:
            if r.cls != new.cls or r.id in visible_ids or r.id == new.id:
                continue
            if new.id in r.seen_with:
                continue
            lost = max(0.0, now - r.t_lost)
            app = r.app.distance(d)
            ratio = (nb[3] - nb[1]) / max(r.box[3] - r.box[1], 1.0)
            vel = r.vel
            sp = float(np.hypot(*vel))
            cap = self.max_speed * diag
            if sp > cap:
                vel = vel * (cap / sp)
            pred = _centre(r.box) + vel * min(lost, 2.0)           # heading on, for a couple of seconds
            dist = float(np.hypot(*(nc - pred)))
            gate = (self.gate_base + self.gate_growth * lost) * diag
            edge_ok = r.edge is not None and r.edge == new_edge
            self.debug.append((r.id, round(app, 2), round(ratio, 2), int(dist), int(gate), edge_ok))
            if app > self.max_app_dist or not 0.5 < ratio < 2.0:
                continue
            if dist > gate and not edge_ok:
                continue
            pos = min(dist / max(gate, 1.0), 1.0) if not edge_ok else 0.3
            scored.append((app + 0.3 * pos, r.id))
        if not scored:
            return new.id
        scored.sort()
        if len(scored) > 1 and scored[1][0] - scored[0][0] < self.min_margin:
            return new.id                                          # two people fit: don't guess
        rid = scored[0][1]
        self.gallery.pop(rid, None)
        self.recalls += 1
        return rid


def _ensure(t):
    if not hasattr(t, "app"):
        t.app = AppearanceModel(alpha=0.15)
        t.seen_with = set()
        t.vel_px_s = np.zeros(2)
        t.last_obs_box, t.last_obs_t = None, None


def _isolated(t, live):
    b = t.box
    for o in live:
        if o is t:
            continue
        ob = o.box
        if min(b[2], ob[2]) > max(b[0], ob[0]) and min(b[3], ob[3]) > max(b[1], ob[1]):
            return False
    return True
