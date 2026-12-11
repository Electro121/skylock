import math

import numpy as np

from tracker_control.follow_controller import FollowController, FollowParams, keep_out
from tracker_control.geometry import CameraModel, quat_to_rot
from tracker_control.target_estimator import TargetEstimator

PITCH = math.radians(40)


def yaw_rot(yaw):
    return quat_to_rot(0, 0, math.sin(yaw / 2), math.cos(yaw / 2))


def test_image_centre_projects_along_camera_axis():
    cam = CameraModel.from_fov(640, 480, 1.2, PITCH)
    (xy, rng) = cam.ground_point(320, 240, [0, 0, 10], yaw_rot(0.0))
    assert np.allclose(xy, [10 / math.tan(PITCH), 0], atol=1e-6)
    assert abs(rng - 10 / math.sin(PITCH)) < 1e-6
    (xy, _) = cam.ground_point(320, 240, [0, 0, 10], yaw_rot(math.pi / 2))
    assert np.allclose(xy, [0, 10 / math.tan(PITCH)], atol=1e-6)


def test_pixel_right_of_centre_is_to_the_right():
    cam = CameraModel.from_fov(640, 480, 1.2, PITCH)
    (xy, _) = cam.ground_point(500, 240, [0, 0, 10], yaw_rot(0.0))
    assert xy[1] < 0                     # right of the drone = -y when facing +x
    assert cam.bearing_error(500) < 0    # turn right


def test_estimator_learns_velocity():
    est = TargetEstimator()
    rng = np.random.default_rng(0)
    for k in range(60):
        t = k * 0.1
        est.update(np.array([1.5 * t, 0.5 * t]) + rng.normal(0, 0.3, 2), 15.0, t)
    _, v = est.state_at(6.0)
    assert np.allclose(v, [1.5, 0.5], atol=0.3)


def test_follow_converges_behind_walking_target():
    fp = FollowParams(altitude=10, camera_pitch=PITCH)
    ctl = FollowController(fp)
    drone = np.array([0.0, 20.0, 10.0])
    yaw = 0.0
    tv = np.array([1.4, 0.0])
    dt = 0.05
    for k in range(int(60 / dt)):
        tp = tv * k * dt
        vx, vy, vz, yr, info = ctl.compute(dt, drone, yaw, tp, tv)
        drone += np.array([vx, vy, vz]) * dt
        yaw += yr * dt
    rel = drone[:2] - tp
    assert abs(np.linalg.norm(rel) - ctl.standoff_distance()) < 0.5
    assert rel[0] < -0.9 * ctl.standoff_distance()          # behind (target walks +x)
    los = math.atan2(-rel[1], -rel[0])
    assert abs(math.remainder(los - yaw, 2 * math.pi)) < math.radians(5)


def test_horizontal_camera():
    cam = CameraModel.from_fov(1280, 720, math.radians(81), 0.0)
    fy = cam.fy
    # feet 10 m ahead of a drone at 3 m: depression atan(3/10) below the optical axis
    v = 360 + fy * 3 / 10
    (xy, _) = cam.ground_point(640, v, [0, 0, 3], yaw_rot(0.0))
    assert np.allclose(xy, [10, 0], atol=1e-6)
    assert cam.ground_point(640, 300, [0, 0, 3], yaw_rot(0.0)) is None     # above the horizon
    # automatic distance is undefined without pitch: fall back instead of dividing by zero
    p = FollowParams(camera_pitch=0.0, distance=0.0)
    assert FollowController(p).standoff_distance() == p.min_distance
    assert FollowController(FollowParams(camera_pitch=0.0, distance=10.0)).standoff_distance() == 10.0


def test_keep_out():
    drone, target = [0.0, 0.0], [5.0, 0.0]                  # person 5 m ahead (+x)
    v, zone = keep_out([1.0, 0.0], [0, 0], [20.0, 0.0], 6.0, 4.0, 1.5)
    assert zone == 'clear' and np.allclose(v, [1.0, 0.0])
    v, zone = keep_out([2.0, 1.0], drone, target, 6.0, 4.0, 1.5)
    assert zone == 'soft' and v[0] < 0 and abs(v[1] - 1.0) < 1e-9     # no closing, sideways kept, backs off
    v, zone = keep_out([-3.0, 0.0], drone, target, 6.0, 4.0, 1.5)
    assert zone == 'soft' and v[0] <= -3.0                              # already retreating: kept
    v, zone = keep_out([2.0, 2.0], drone, [3.0, 0.0], 6.0, 4.0, 1.5)
    assert zone == 'hard' and np.allclose(v, [-1.5, 0.0])
    v, zone = keep_out([1.0, 0.0], drone, target, 0.0, 0.0, 1.5)
    assert zone == 'clear'                                              # disabled


def test_fence_blocks_outward_motion_only():
    from tracker_control.follow_controller import fence
    assert np.allclose(fence([1.0, 0.5], [49.5, 0.0], 50.0), [0.0, 0.5])
    assert np.allclose(fence([-1.0, 0.5], [49.5, 0.0], 50.0), [-1.0, 0.5])
    assert np.allclose(fence([1.0, 0.5], [30.0, 0.0], 50.0), [1.0, 0.5])


def test_person_turning_back_is_never_crossed():
    """Walking person turns round toward the drone: the speed-limited drone must swing round
    them, not fly through them (the desired bearing must not run ahead of the drone)."""
    fp = FollowParams(altitude=5, distance=13.0, camera_pitch=0.0, v_max_xy=1.5, a_max_xy=1.5)
    ctl = FollowController(fp)
    drone = np.array([0.0, -13.0, 5.0])
    tp = np.array([0.0, 0.0])
    yaw, dt, closest = math.pi / 2, 0.05, np.inf
    for k in range(int(80 / dt)):
        tv = np.array([0.0, 1.2]) if k * dt < 20 else np.array([0.0, -1.2])   # north, then back south
        tp = tp + tv * dt
        vx, vy, vz, yr, _ = ctl.compute(dt, drone, yaw, tp, tv)
        drone += np.array([vx, vy, vz]) * dt
        yaw += yr * dt
        closest = min(closest, float(np.linalg.norm(drone[:2] - tp)))
    assert closest > 10.0                                  # old open-loop bearing: 8.1 m
    rel = drone[:2] - tp
    assert rel[1] > 0.8 * fp.distance                      # ended up behind (north of) the person


def _project(cam, X, p, R):
    """World point -> pixel (u, v) for the camera at pose (p, R)."""
    c = np.asarray(p, float) + R @ cam.offset
    d = cam.R_bo.T @ (R.T @ (np.asarray(X, float) - c))
    return cam.fx * d[0] / d[2] + cam.cx, cam.fy * d[1] / d[2] + cam.cy


def _person_box(cam, r, h_drone, R_true, height=1.7, width=0.5):
    p = [0.0, 0.0, h_drone]
    u0, y2 = _project(cam, [r, 0, 0], p, R_true)
    _, y1 = _project(cam, [r, 0, height], p, R_true)
    half = cam.fx * width / 2 / r
    return (u0 - half, y1, u0 + half, y2)


def _pitch(a):                          # nose down for a > 0 (body FLU, rotation about y)
    from tracker_control.geometry import rot_y
    return rot_y(a)


def test_locate_person_level_camera_low_altitude():
    """Fixed level camera 3 m up, person 8 m away: the size cue holds the range where the feet
    cue is thrown off by pitch and height errors (2026-10-27 flight: drone backed off too far)."""
    from tracker_control.geometry import locate_person
    cam = CameraModel.from_fov(1280, 720, math.radians(81), 0.0)
    level = np.eye(3)
    box = _person_box(cam, 8.0, 3.0, level)
    m = locate_person(cam, box, [0, 0, 3.0], level, 0.0, 720)
    assert m['source'] == 'fused' and abs(m['range'] - 8.0) < 0.05
    assert abs(m['r_size'] - 8.0) < 0.05 and abs(m['r_ground'] - 8.0) < 0.05

    # the drone is 3 deg nose-up but the pose says level (latency / mount error)
    box = _person_box(cam, 8.0, 3.0, _pitch(math.radians(-3)))
    m = locate_person(cam, box, [0, 0, 3.0], level, 0.0, 720)
    assert abs(m['r_ground'] - 8.0) > 1.0                 # feet alone: off by more than a metre
    assert abs(m['r_size'] - 8.0) < 0.3                   # size: barely moved
    assert abs(m['range'] - 8.0) < abs(m['r_ground'] - 8.0) / 2

    # baro says 4 m, the drone is at 3 m
    box = _person_box(cam, 8.0, 3.0, level)
    m = locate_person(cam, box, [0, 0, 4.0], level, 0.0, 720)
    assert abs(m['r_ground'] - 8.0) > 2.0
    assert abs(m['range'] - 8.0) < 1.0


def test_locate_person_crouching_uses_the_closer_cue():
    from tracker_control.geometry import locate_person
    cam = CameraModel.from_fov(1280, 720, math.radians(81), 0.0)
    level = np.eye(3)
    box = _person_box(cam, 8.0, 3.0, level, height=0.9, width=0.4)     # crouching: half height
    m = locate_person(cam, box, [0, 0, 3.0], level, 0.0, 720)
    assert m['range'] < 8.5                                # never reads the person as farther away
    # feet below the image: the head on a plane person_height up
    box = _person_box(cam, 4.0, 3.0, level)
    assert box[3] > 720
    m = locate_person(cam, (box[0], box[1], box[2], 719.0), [0, 0, 3.0], level, 0.0, 720)
    assert m['source'] == 'head' and abs(m['range'] - 4.0) < 0.1


def test_locate_person_legs_hidden_reads_closer():
    """Legs behind a car: the box bottom is the waist, which on the ground reads too far."""
    from tracker_control.geometry import locate_person
    cam = CameraModel.from_fov(1280, 720, math.radians(81), 0.0)
    level = np.eye(3)
    full = _person_box(cam, 5.0, 3.0, level)
    _, waist = _project(cam, [5.0, 0, 1.0], [0, 0, 3.0], level)
    box = (full[0], full[1], full[2], waist)             # only 1.0-1.7 m of the person visible
    m = locate_person(cam, box, [0, 0, 3.0], level, 0.0, 720)
    assert m['range'] > 6.5                               # without calibration: waist on the ground
    m = locate_person(cam, box, [0, 0, 3.0], level, 0.0, 720, head_drop=3.0 - 1.7)
    assert m['source'] == 'closer' and abs(m['range'] - 5.0) < 0.2


def test_locate_person_head_capped_at_the_bottom_edge():
    """Feet below the image: the person is closer than where the bottom image edge meets the ground."""
    from tracker_control.geometry import locate_person
    cam = CameraModel.from_fov(1280, 720, math.radians(81), 0.0)
    level = np.eye(3)
    box = _person_box(cam, 4.0, 3.0, level)
    m = locate_person(cam, (box[0], box[1], box[2], 719.0), [0, 0, 3.0], level, 0.0, 720, head_drop=0.3)
    edge = 3.0 / math.tan(cam.bottom_depression())
    assert m['source'] == 'head' and m['range'] <= edge + 1e-6 < 13.0


def test_keep_out_brakes_earlier_with_delay():
    v0, _ = keep_out([1.5, 0.0], [0, 0], [7.0, 0.0], 6.0, 4.0, 1.5, 0.8)
    v1, _ = keep_out([1.5, 0.0], [0, 0], [7.0, 0.0], 6.0, 4.0, 1.5, 0.8, 0.4)
    assert v1[0] < v0[0] < 1.5
    # the capped speed stops inside the 1 m left: v delay + v^2 / 2a
    assert v1[0] * 0.4 + v1[0] ** 2 / 1.6 <= 1.0 + 1e-9
