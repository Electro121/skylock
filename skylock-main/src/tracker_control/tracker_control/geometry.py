"""Camera geometry: pixel -> world ray -> point on the ground.

Frames
  world  ENU (MAVROS local frame: x east, y north, z up; z = 0 at the home/ground)
  body   FLU (x forward, y left, z up), as reported by MAVROS local_position/pose
  camera FLU body of the camera, mounted pitched down by `pitch` about body y
  optical  x right, y down, z forward (pinhole / image convention)

A pixel (u, v) defines the optical ray d_o = [(u - cx)/fx, (v - cy)/fy, 1].
It is rotated into the world, d_w = R_wb · R_bc · R_co · d_o, and intersected
with the ground plane z = ground_z from the camera centre. For a person the
pixel used is the bottom-centre of the box (the feet), which lies on the ground.
"""
import math

import numpy as np

# optical -> camera-FLU:  x_c = z_o,  y_c = -x_o,  z_c = -y_o
R_CO = np.array([[0.0, 0.0, 1.0],
                 [-1.0, 0.0, 0.0],
                 [0.0, -1.0, 0.0]])


def quat_to_rot(x, y, z, w):
    """Rotation matrix from a unit quaternion (x, y, z, w)."""
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def yaw_of(R):
    return math.atan2(R[1, 0], R[0, 0])


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def wrap(a):
    return math.remainder(a, 2 * math.pi)


class CameraModel:
    def __init__(self, fx, fy, cx, cy, pitch_rad, offset=(0.0, 0.0, 0.0)):
        self.fx, self.fy, self.cx, self.cy = fx, fy, cx, cy
        self.R_bo = rot_y(pitch_rad) @ R_CO          # optical -> body
        self.offset = np.asarray(offset, float)       # camera position in body frame

    @classmethod
    def from_fov(cls, width, height, hfov, pitch_rad, offset=(0.0, 0.0, 0.0)):
        f = width / (2 * math.tan(hfov / 2))
        return cls(f, f, width / 2, height / 2, pitch_rad, offset)

    def ray_world(self, u, v, R_wb):
        d = np.array([(u - self.cx) / self.fx, (v - self.cy) / self.fy, 1.0])
        d = R_wb @ (self.R_bo @ d)
        return d / np.linalg.norm(d)

    def ground_point(self, u, v, p_wb, R_wb, ground_z=0.0, max_range=120.0):
        """World (x, y) where pixel (u, v) hits the ground, and the slant range; None if no hit."""
        c = np.asarray(p_wb, float) + R_wb @ self.offset
        d = self.ray_world(u, v, R_wb)
        if d[2] > -0.05:                               # ray (almost) parallel to / away from ground
            return None
        s = (ground_z - c[2]) / d[2]
        if s <= 0 or s > max_range:
            return None
        hit = c + s * d
        return hit[:2], s

    def bottom_depression(self):
        """Angle below the horizon of the bottom image row's centre, drone level [rad]."""
        d = self.R_bo @ np.array([0.0, self.cy / self.fy, 1.0])     # v = 2 cy: bottom row
        return math.atan2(-d[2], math.hypot(d[0], d[1]))

    def bearing_error(self, u):
        """Yaw angle to rotate so pixel column u is centred (+ = target is left, turn left)."""
        return -math.atan2(u - self.cx, self.fx)


def _slope(d):
    """tan(elevation) of a world ray (+ = above the horizon)."""
    return d[2] / max(math.hypot(d[0], d[1]), 1e-9)


def locate_person(cam, box, p_wb, R_wb, ground_z, image_height, person_height=1.7,
                  person_height_std=0.15, height_std=0.5, attitude_std=math.radians(1.5),
                  edge=3.0, aspect_min=1.5, head_drop=None):
    """Ground position of a standing person from their box, fusing two range cues.

    ground  the feet ray hits the ground: r = h / tan(depression). With a level camera the
            feet are only ~10-25 deg down, where an attitude error de moves r by
            r (1 + tan^2) / tan * de and a height error dh by r dh / h -- metres at 3 m up.
    size    the person spans the rays to the head and the feet: for an upright person of
            height H at horizontal distance r, tan(e_head) - tan(e_feet) = H / r exactly,
            whatever the drone's height (no baro / ground reference) and nearly whatever
            its pitch (both rays move together). Error: the person's height (~9 %).
    Both cues are weighted by their variance. A crouching or partly hidden person shrinks the
    box and the size cue reads too far: when the cues disagree beyond 3 sigma the closer one
    is used (the safe side), and a squat box (h / w < aspect_min) is not used for size.
    A squat box (legs hidden behind a car or a wall, or crouching) gives no size cue, and its bottom
    edge may be the waist rather than the feet, which reads too far: then the calibrated head plane
    (below) is a second cue and the closer of the two is used.
    When the feet are below the image the head is put on a plane `head_drop` [m] below the
    camera: the caller calibrates it from full-body frames (range x head slope), which takes out
    the drone's height error; without it, h - person_height (poor at a few metres up). Either way
    the range is capped where the feet would enter the image (feet below the bottom edge = closer).

    box = (x1, y1, x2, y2) pixels. Returns None or a dict: xy, std (1-sigma, m), range,
    r_ground, r_size, source ('fused' | 'ground' | 'size' | 'head' | 'closer').
    """
    x1, y1, x2, y2 = box
    u = 0.5 * (x1 + x2)
    c = np.asarray(p_wb, float) + R_wb @ cam.offset
    h = c[2] - ground_z
    feet_ok, head_ok = y2 < image_height - edge, y1 > edge
    d_feet, d_head = cam.ray_world(u, y2, R_wb), cam.ray_world(u, y1, R_wb)
    s_feet, s_head = _slope(d_feet), _slope(d_head)

    def plane_range(slope, dz):
        if slope >= -0.02 or dz <= 0.1:          # ray (nearly) level: no usable hit
            return None, None
        r = dz / -slope
        std = math.hypot(r * height_std / dz, r * (1 + slope * slope) / -slope * attitude_std)
        return r, std

    def head_range():
        if head_drop is not None:
            if s_head >= -0.02 or head_drop <= 0.1:
                return None, None
            r = head_drop / -s_head
            return r, math.hypot(r * person_height_std / head_drop, r * (1 + s_head * s_head) / -s_head * attitude_std)
        return plane_range(s_head, h - person_height)

    r_g = std_g = r_s = std_s = None
    if feet_ok:
        r_g, std_g = plane_range(s_feet, h)
        box_h = y2 - y1
        if head_ok and box_h >= aspect_min * max(x2 - x1, 1.0) and s_head - s_feet > 1e-3:
            r_s = person_height / (s_head - s_feet)
            std_s = r_s * (person_height_std / person_height + 2.0 / max(box_h, 1.0))
        if r_g is None and r_s is None:
            return None
        if r_s is None and r_g is not None and head_ok and head_drop is not None:
            r_h, std_h = head_range()
            if r_h is not None and r_h < r_g:
                r, std, src = r_h, max(std_h, 0.5 * (r_g - r_h)), 'closer'
            else:
                r, std, src = r_g, std_g, 'ground'
        elif r_s is None:
            r, std, src = r_g, std_g, 'ground'
        elif r_g is None:
            r, std, src = r_s, std_s, 'size'
        elif abs(r_s - r_g) > 3.0 * math.hypot(std_s, std_g):
            r, std, src = min(r_s, r_g), max(std_s, std_g, 0.5 * abs(r_s - r_g)), 'closer'
        else:
            w_g, w_s = 1.0 / std_g ** 2, 1.0 / std_s ** 2
            r, std, src = (w_g * r_g + w_s * r_s) / (w_g + w_s), (w_g + w_s) ** -0.5, 'fused'
        az_ray = cam.ray_world(u, 0.5 * (y1 + y2), R_wb)
    elif head_ok:
        r, std = head_range()
        if r is None:
            return None
        s_bottom = _slope(cam.ray_world(u, image_height, R_wb))
        if s_bottom < -0.02 and h > 0.1:
            r = min(r, h / -s_bottom)        # the feet are below the image: closer than its bottom edge
        src, az_ray = 'head', d_head
    else:
        return None
    az = math.atan2(az_ray[1], az_ray[0])
    xy = c[:2] + r * np.array([math.cos(az), math.sin(az)])
    return {'xy': xy, 'std': float(std), 'range': float(r), 'r_ground': r_g, 'r_size': r_s, 'source': src,
            's_head': s_head if head_ok else None, 'h': h}
