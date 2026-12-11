"""Follow guidance: where the drone should be relative to the target, and how to get there.

Geometry
  The drone stands off at horizontal distance D and altitude H from the target,
  on bearing b (angle of the target->drone vector):
      p_des = p_target + D [cos b, sin b],   z_des = H
  With a fixed camera pitched down by theta, the target is centred vertically
  when (H - h_c) / D = tan(theta)  (h_c = height of the person's centre), so by
  default D is derived from H:  D_auto = (H - h_c) / tan(theta).
  A (near-)horizontal camera has no such relation: set `distance` explicitly; with
  distance = 0 the closest allowed distance is used.

Bearing (follow modes)
  behind        when the target walks (|v| > v_min), swing round to stand behind
                it (b -> heading + 180 deg) at a limited angular rate; when it
                stops, keep the current bearing (no needless circling)
  The bearing turns no faster than the drone can fly round (half of v_max_xy / D)
  and never leads the drone's actual bearing by more than `bearing_lead_max`:
  otherwise, when the person turns back, p_des would land on the far side of
  them and the straight path to it would cross the person.
  hold_bearing  keep the bearing captured when following started
  orbit         rotate the bearing at a constant rate (circle the target)

Translation (velocity command, ENU)
  v = v_target + d(p_des)/dt|bearing + Kp e + Ki ∫e,   e = p_des - p
  The target-velocity feed-forward is what lets the drone keep up with a moving
  person without a steady-state lag; the PI term removes the residual error.
  Below `stand_speed` the person counts as standing: no feed-forward, so estimator
  noise does not make the drone creep about -- it holds its spot and keeps facing them.
  The command is saturated in speed and rate-limited in acceleration.

Heading
  yaw_rate = K_psi * e_psi + LOS rate feed-forward, where e_psi comes from the
  image (pixel offset of the target from the image centre) when a fresh
  detection exists -- lowest latency -- otherwise from the estimated geometry.
"""
import math
from dataclasses import dataclass

import numpy as np

from tracker_control.geometry import wrap

MIN_AUTO_PITCH = math.radians(5.0)      # below this the automatic stand-off distance is undefined


def keep_out(v_xy, drone_xy, target_xy, soft, hard, v_back, a_brake=0.0, delay=0.0):
    """Last safety filter on a horizontal velocity command near the person.

    Outside `soft` [m], with `a_brake` > 0, the speed toward the target is capped so the drone
    can stop before the soft zone, even when the person stops and the estimate of their speed
    lags: v delay + v^2 / (2 a_brake) <= d - soft, where `delay` [s] is the command-to-response
    lag (video, link, PX4) spent at full speed before braking starts. Inside `soft` the component of v toward
    the target is removed and a back-off velocity grows linearly to `v_back` at `hard`; inside
    `hard` the drone only backs away at `v_back`. Returns (v_xy, zone): 'clear' | 'soft' | 'hard'.
    """
    v = np.asarray(v_xy, float)
    rel = np.asarray(target_xy, float) - np.asarray(drone_xy, float)
    d = float(np.linalg.norm(rel))
    if soft <= 0:
        return v, 'clear'
    u = rel / d if d > 1e-6 else np.array([1.0, 0.0])      # unit vector drone -> target
    if d >= soft:
        if a_brake > 0:
            ad = a_brake * delay
            lim = math.sqrt(ad * ad + 2.0 * a_brake * (d - soft)) - ad
            closing = float(v @ u)
            if closing > lim:
                v = v - (closing - lim) * u
        return v, 'clear'
    if d <= hard:
        return -v_back * u, 'hard'
    closing = float(v @ u)
    if closing > 0:
        v = v - closing * u
    return v - v_back * (soft - d) / max(soft - hard, 1e-6) * u, 'soft'


def fence(v_xy, drone_xy, radius, margin=1.0):
    """Remove the outward component of a horizontal velocity within `margin` of the geofence."""
    v = np.asarray(v_xy, float)
    r = float(np.linalg.norm(drone_xy))
    if r < radius - margin or r < 1e-6:
        return v
    out = np.asarray(drone_xy, float) / r
    radial = float(v @ out)
    return v - radial * out if radial > 0 else v


@dataclass
class FollowParams:
    altitude: float = 10.0
    distance: float = 0.0              # <= 0: automatic from altitude & camera pitch
    min_distance: float = 5.0
    max_distance: float = 40.0
    camera_pitch: float = math.radians(40.0)
    target_centre_height: float = 0.9
    mode: str = 'behind'               # behind | hold_bearing | orbit
    orbit_rate: float = math.radians(10.0)
    behind_min_speed: float = 0.6
    stand_speed: float = 0.3
    bearing_rate_max: float = math.radians(15.0)
    bearing_lead_max: float = math.radians(30.0)
    kp_xy: float = 0.8
    ki_xy: float = 0.05
    i_max: float = 2.0
    kp_z: float = 0.8
    kp_yaw: float = 1.5
    v_max_xy: float = 10.0
    v_max_z: float = 2.0
    a_max_xy: float = 3.0
    yaw_rate_max: float = math.radians(60.0)
    min_altitude: float = 3.0
    geofence_radius: float = 160.0
    ground_z: float = 0.0              # local z of the ground: altitude / min_altitude are local z too


class FollowController:
    def __init__(self, params: FollowParams):
        self.p = params
        self.reset()

    def reset(self, bearing=None):
        self.bearing = bearing
        self.integral = np.zeros(2)
        self.v_cmd = np.zeros(2)

    def standoff_distance(self):
        p = self.p
        if p.distance > 0:
            d = p.distance
        elif p.camera_pitch > MIN_AUTO_PITCH:
            d = (p.altitude - p.ground_z - p.target_centre_height) / math.tan(p.camera_pitch)
        else:
            d = p.min_distance
        return float(np.clip(d, p.min_distance, p.max_distance))

    def _update_bearing(self, dt, drone_xy, target_xy, target_v, D):
        p = self.p
        current = math.atan2(drone_xy[1] - target_xy[1], drone_xy[0] - target_xy[0])
        if self.bearing is None:
            self.bearing = current
        prev = self.bearing
        rate = min(p.bearing_rate_max, 0.5 * p.v_max_xy / max(D, 1.0))
        if p.mode == 'orbit':
            self.bearing = wrap(self.bearing + float(np.clip(p.orbit_rate, -rate, rate)) * dt)
        elif p.mode == 'behind':
            speed = float(np.hypot(*target_v))
            if speed > p.behind_min_speed:
                desired = math.atan2(-target_v[1], -target_v[0])
                step = np.clip(wrap(desired - self.bearing), -rate * dt, rate * dt)
                self.bearing = wrap(self.bearing + step)
        # hold_bearing: unchanged
        lead = wrap(self.bearing - current)
        if abs(lead) > p.bearing_lead_max:
            self.bearing = wrap(current + math.copysign(p.bearing_lead_max, lead))
        return wrap(self.bearing - prev) / dt if dt > 0 else 0.0

    def compute(self, dt, drone_xyz, drone_yaw, target_xy, target_v, image_yaw_error=None):
        """Returns (vx, vy, vz, yaw_rate) in ENU and a dict of internals for logging."""
        p = self.p
        drone_xy = np.asarray(drone_xyz[:2], float)
        target_xy = np.asarray(target_xy, float)
        target_v = np.asarray(target_v, float)
        if np.hypot(*target_v) < p.stand_speed:
            target_v = np.zeros(2)
        D = self.standoff_distance()

        bearing_rate = self._update_bearing(dt, drone_xy, target_xy, target_v, D)
        u = np.array([math.cos(self.bearing), math.sin(self.bearing)])
        p_des = target_xy + D * u     # the geofence is applied to the velocity command (fence())

        # translation: feed-forward + PI on position error
        e = p_des - drone_xy
        self.integral = np.clip(self.integral + e * dt, -p.i_max, p.i_max)
        ff = target_v + D * bearing_rate * np.array([-u[1], u[0]])
        v = ff + p.kp_xy * e + p.ki_xy * self.integral
        n = np.linalg.norm(v)
        if n > p.v_max_xy:
            v *= p.v_max_xy / n
        dv = v - self.v_cmd
        n = np.linalg.norm(dv)
        if n > p.a_max_xy * dt:
            dv *= p.a_max_xy * dt / n
        self.v_cmd = self.v_cmd + dv

        # altitude
        z_des = max(p.altitude, p.min_altitude)
        vz = float(np.clip(p.kp_z * (z_des - drone_xyz[2]), -p.v_max_z, p.v_max_z))

        # heading: look at the target
        rel = target_xy - drone_xy
        los = math.atan2(rel[1], rel[0])
        e_psi = image_yaw_error if image_yaw_error is not None else wrap(los - drone_yaw)
        rel_v = target_v - self.v_cmd
        los_rate = (rel[0] * rel_v[1] - rel[1] * rel_v[0]) / max(rel @ rel, 1.0)
        yaw_rate = float(np.clip(p.kp_yaw * e_psi + los_rate, -p.yaw_rate_max, p.yaw_rate_max))

        info = {'p_des': p_des, 'distance': float(np.linalg.norm(rel)), 'standoff': D,
                'bearing': self.bearing, 'error': float(np.linalg.norm(e))}
        return self.v_cmd[0], self.v_cmd[1], vz, yaw_rate, info
