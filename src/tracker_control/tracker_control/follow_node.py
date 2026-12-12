"""Follow node: geolocates the locked target, estimates its motion and flies the drone.

Flight state machine (PX4 offboard via MAVROS)

  DISCONNECTED --fcu connected--> LANDED --takeoff (disarmed only)--> TAKEOFF --at altitude--> HOVER
  LANDED / PILOT (flying, person locked) --track--> ENGAGE --OFFBOARD--> FOLLOW
  HOVER (person locked) --track--> FOLLOW
     track keeps the height the drone has and the distance it is at (never closer than
     `keepout_soft` + 2 m, nor so close that the person's feet leave the fixed camera's view).
     Nothing follows without track: locking a person alone never moves the drone, and once
     the lock is released (or the operator presses hover) track is needed again.
  HOVER holds the position and height it was entered at.
  FOLLOW --target lost--> (coast on prediction for `coast_time`) --> SEARCH
  SEARCH --target re-acquired--> FOLLOW ;  --lock released / timeout--> HOVER
  any airborne state --land--> LANDING --disarmed--> LANDED
  ENGAGE / HOVER / FOLLOW / SEARCH --disarmed (kill switch, crash detection)--> LANDED
  any airborne state --pilot leaves OFFBOARD--> PILOT (we stop commanding; TAKEOFF / ENGAGE too,
                       once OFFBOARD was reached, so a safety pilot's mode switch is never undone)
  TAKEOFF / ENGAGE --OFFBOARD not reached within `takeoff_timeout`--> PILOT (armed) / LANDED
  airborne, no drone pose for `pose_timeout` --> zero-velocity setpoints until it returns
  FOLLOW / SEARCH --no camera frame for `video_timeout`--> HOVER (real video link dropped)

Target position: the feet on the ground fused with the person's apparent size
(geometry.locate_person), so a fixed level camera at a few metres does not misjudge the range by
metres from a degree of pitch or a baro offset. Heights are above the ground the drone stood on
(`ground_z_auto`: the local z while disarmed), not above the EKF origin.

Keep-out: every airborne velocity command passes keep_out() while the target position is
known (seen within `coast_time`): inside `keepout_soft` no motion toward the person, inside
`keepout_hard` back away and climb. Then the geofence (no outward motion at the fence) and the
speed limit `v_max_xy` apply to every command, whatever the state.

Subscribes  /mavros/state, /mavros/local_position/pose, tracking/target, camera/camera_info
Publishes   /mavros/setpoint_raw/local (velocity + yaw-rate setpoints, 20 Hz)
            follow/status (FollowStatus), follow/target_pose (PoseStamped, ENU)
Services    follow/command (Command): arm | disarm | takeoff | track | land | hover | follow_mode <m> |
            distance <m|auto> | altitude <m> | orbit_rate <deg/s> |
            move "<forward> <left>" [m, body frame] | yaw <deg>   (move/yaw: HOVER only)
"""
import bisect
import math
import os
import time
from collections import deque

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from mavros_msgs.msg import PositionTarget, State
from mavros_msgs.srv import CommandBool, ParamSetV2, SetMode
from rcl_interfaces.msg import ParameterType, ParameterValue
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo
from tracker_interfaces.msg import FollowStatus, TargetState
from tracker_interfaces.srv import Command

from tracker_control.follow_controller import FollowController, FollowParams, fence, keep_out
from tracker_control.geometry import CameraModel, locate_person, quat_to_rot, wrap, yaw_of
from tracker_control.target_estimator import TargetEstimator

# velocity + yaw-rate setpoint: ignore position, acceleration and yaw
TYPE_MASK_VEL_YAWRATE = (PositionTarget.IGNORE_PX | PositionTarget.IGNORE_PY | PositionTarget.IGNORE_PZ |
                         PositionTarget.IGNORE_AFX | PositionTarget.IGNORE_AFY | PositionTarget.IGNORE_AFZ |
                         PositionTarget.IGNORE_YAW)
AIRBORNE = ('TAKEOFF', 'ENGAGE', 'HOVER', 'FOLLOW', 'SEARCH')
ENGAGING = ('TAKEOFF', 'ENGAGE')        # waiting for OFFBOARD


def stamp_to_sec(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


class PoseBuffer:
    """Recent drone poses, so a detection is geolocated with the pose at its capture time."""

    def __init__(self, horizon=2.0):
        self.horizon = horizon
        self.t, self.data = deque(), deque()

    def add(self, t, p, R):
        self.t.append(t)
        self.data.append((p, R))
        while self.t and self.t[0] < t - self.horizon:
            self.t.popleft()
            self.data.popleft()

    def at(self, t, slack=0.3):
        """Pose nearest to t; None when t is more than `slack` [s] outside the history (stale pose
        or a frame older than the buffer: geolocating it with another pose would be wrong)."""
        if not self.t or t < self.t[0] - slack or t > self.t[-1] + slack:
            return None
        ts = list(self.t)
        i = bisect.bisect_left(ts, t)
        if i == 0:
            return self.data[0]
        if i >= len(ts):
            return self.data[-1]
        return self.data[i] if ts[i] - t < t - ts[i - 1] else self.data[i - 1]


class FollowNode(Node):
    def __init__(self):
        super().__init__('follow')
        d = FollowParams()
        decl = self.declare_parameters('', [
            ('altitude', d.altitude), ('distance', d.distance), ('mode', d.mode),
            ('orbit_rate_deg', math.degrees(d.orbit_rate)),
            ('bearing_rate_deg', math.degrees(d.bearing_rate_max)),
            ('camera_pitch_deg', 40.0), ('camera_hfov', 1.2), ('camera_offset', [0.12, 0.0, 0.20]),
            ('target_centre_height', d.target_centre_height),
            ('kp_xy', d.kp_xy), ('ki_xy', d.ki_xy), ('kp_z', d.kp_z), ('kp_yaw', d.kp_yaw),
            ('v_max_xy', d.v_max_xy), ('v_max_z', d.v_max_z), ('a_max_xy', d.a_max_xy),
            ('yaw_rate_max_deg', math.degrees(d.yaw_rate_max)),
            ('min_altitude', d.min_altitude), ('geofence_radius', d.geofence_radius),
            ('coast_time', 3.0), ('search_yaw_rate_deg', 25.0),
            ('target_accel_std', 1.5), ('ground_z', 0.0),
            ('setpoint_rate', 20.0),
            ('video_timeout', 0.0),          # [s] 0 = off (simulation)
            ('pose_latency', 0.0),           # [s] drone pose sample -> arrival here (telemetry link delay)
            ('pose_timeout', 0.5),           # [s] no drone pose -> zero velocity (never fly on a stale pose)
            ('takeoff_timeout', 10.0),       # [s] OFFBOARD not reached -> give up the takeoff / engage
            ('track_distance_max', 20.0),    # [m] track: farthest stand-off taken from the current distance
            ('person_height', 1.7),          # [m] range from the apparent size; head plane when feet are cut
            ('person_height_std', 0.15),     # [m] how far a person may differ from person_height
            ('height_std', 0.5),             # [m] drone height error (baro) for the feet-on-ground range
            ('attitude_std_deg', 1.5),       # [deg] attitude error at the frame (sync, mount) for the same
            ('ground_z_auto', True),         # ground = local z while disarmed (else `ground_z`)
            ('standoff_min', 0.0),           # [m] closest follow distance; 0 = keepout_soft + 2
            ('feet_margin_deg', 3.0),        # [deg] feet this far above the bottom image edge at the stand-off
            ('record_dir', ''),              # flight recorder CSV directory ('' = off)
            ('keepout_soft', 4.0),           # [m] no motion toward the person inside this
            ('keepout_hard', 2.5),           # [m] back away + climb inside this
            ('approach_decel', 0.8),         # [m/s^2] approach speed lets the drone stop before keepout_soft
            ('brake_delay', 0.4),            # [s] command -> response lag assumed by that braking curve
            ('calib_aspect_min', 2.2),       # box h/w for a standing person: head calibration only from these
            ('target_timeout', 2.0),         # [s] video arriving but no target message (perception dead) -> hover
            ('px4_params', ['']),
        ])
        prm = {x.name: x.value for x in decl}
        self.prm = prm
        self.fp = FollowParams(
            altitude=prm['altitude'], distance=prm['distance'], mode=prm['mode'],
            orbit_rate=math.radians(prm['orbit_rate_deg']),
            bearing_rate_max=math.radians(prm['bearing_rate_deg']), camera_pitch=math.radians(prm['camera_pitch_deg']),
            target_centre_height=prm['target_centre_height'],
            kp_xy=prm['kp_xy'], ki_xy=prm['ki_xy'], kp_z=prm['kp_z'], kp_yaw=prm['kp_yaw'],
            v_max_xy=prm['v_max_xy'], v_max_z=prm['v_max_z'], a_max_xy=prm['a_max_xy'],
            yaw_rate_max=math.radians(prm['yaw_rate_max_deg']),
            min_altitude=prm['min_altitude'], geofence_radius=prm['geofence_radius'])
        self.controller = FollowController(self.fp)
        self.estimator = TargetEstimator(accel_std=prm['target_accel_std'])
        self.camera = None
        self.poses = PoseBuffer()

        self.fsm = 'DISCONNECTED'
        self.mav_state = State()
        self.pose = None                     # (p, R, yaw)
        self.pose_t = 0.0                    # receive time of self.pose
        self.offboard_seen, self.takeoff_t = False, 0.0
        self.offboard_requested = False
        self.follow_enabled = False          # set by track; nothing follows without it
        self.hold_z = None
        self.hold_xy, self.hold_yaw = None, 0.0
        self.target_status = TargetState.NONE
        self.target_id = -1
        self.target_msg_t = None             # last tracking/target message (perception heartbeat)
        self.last_target_seen = 0.0
        self.last_target_rx = 0.0     # when that measurement arrived here (last_target_seen is capture time)
        self.image_bearing, self.image_bearing_t = None, 0.0   # world bearing of the target in the image
        self.params_sent = False
        self.last_request = 0.0
        self.search_dir = 1.0
        self.last_frame_t = None
        self.keepout_zone = 'clear'
        self.ground_z = float(prm['ground_z'])
        self.ground_known = not prm['ground_z_auto']      # configured ground is known from the start
        self.min_height = float(prm['min_altitude'])     # above the ground; fp.min_altitude is absolute z
        self.fp.min_altitude, self.fp.ground_z = self.ground_z + self.min_height, self.ground_z
        self.meas = None                     # last locate_person result (flight recorder)
        self.head_level = None               # [m] the head's height (drone height frame), from full-body frames
        self.cmd = (0.0, 0.0, 0.0, 0.0)
        self.rec, self.rec_t = None, 0.0
        self.takeoff_armed = False

        self.sp_pub = self.create_publisher(PositionTarget, '/mavros/setpoint_raw/local', 10)
        self.status_pub = self.create_publisher(FollowStatus, 'follow/status', 10)
        self.target_pose_pub = self.create_publisher(PoseStamped, 'follow/target_pose', 10)
        self.create_subscription(State, '/mavros/state', self.on_state, 10)
        self.create_subscription(PoseStamped, '/mavros/local_position/pose', self.on_pose, qos_profile_sensor_data)
        self.create_subscription(TargetState, 'tracking/target', self.on_target, 10)
        self.create_subscription(CameraInfo, 'camera/camera_info', self.on_camera_info, 2)
        self.create_service(Command, 'follow/command', self.on_command)
        self.arming = self.create_client(CommandBool, '/mavros/cmd/arming')
        self.set_mode = self.create_client(SetMode, '/mavros/set_mode')
        self.param_set = self.create_client(ParamSetV2, '/mavros/param/set')

        self.dt = 1.0 / prm['setpoint_rate']
        self.last_tick = time.monotonic()
        self.create_timer(self.dt, self.tick)

    # ------------------------------------------------------------------ inputs

    def on_state(self, msg):
        self.mav_state = msg

    def on_pose(self, msg):
        q = msg.pose.orientation
        R = quat_to_rot(q.x, q.y, q.z, q.w)
        p = np.array([msg.pose.position.x, msg.pose.position.y, msg.pose.position.z])
        self.pose, self.pose_t = (p, R, yaw_of(R)), self.now()
        if self.prm['ground_z_auto'] and self.mav_state.connected and not self.mav_state.armed:
            # standing on the ground: that is the zero of every height (the EKF origin is not --
            # it is where the estimator started, and the baro drifts before take-off)
            self.ground_z = float(p[2]) if not self.ground_known else 0.9 * self.ground_z + 0.1 * float(p[2])
            self.ground_known = True
            self.fp.min_altitude, self.fp.ground_z = self.ground_z + self.min_height, self.ground_z
        # sample time = receive time - telemetry delay, same clock as the camera frames
        self.poses.add(self.pose_t - self.prm['pose_latency'], p, R)

    def on_camera_info(self, msg):
        self.last_frame_t = self.now()       # one CameraInfo per frame: doubles as a video heartbeat
        if self.camera is None and msg.k[0] > 0:
            off = self.prm['camera_offset']
            self.camera = CameraModel(msg.k[0], msg.k[4], msg.k[2], msg.k[5],
                                      math.radians(self.prm['camera_pitch_deg']), off)
            self.get_logger().info(f'camera fx={msg.k[0]:.1f} cx={msg.k[2]:.1f} cy={msg.k[5]:.1f}')

    def on_target(self, msg):
        self.target_status = msg.status
        self.target_msg_t = self.now()
        if msg.track_id != self.target_id:  # another person: never mix their positions
            self.target_id = msg.track_id
            self.head_level = None
            self.estimator.reset()
            self.controller.reset()
        if msg.status == TargetState.NONE:
            self.estimator.reset()
            self.follow_enabled = False
            return
        if msg.status != TargetState.TRACKING:
            if msg.lost_for > 2.0:
                self.head_level = None       # may come back as someone else: recalibrate on them
            return
        if self.camera is None:
            self.camera = CameraModel.from_fov(msg.image_width, msg.image_height, self.prm['camera_hfov'],
                                               math.radians(self.prm['camera_pitch_deg']),
                                               self.prm['camera_offset'])
        t = stamp_to_sec(msg.header.stamp)
        pose = self.poses.at(t)
        if pose is None:
            return
        tr = msg.track
        u = (tr.x1 + tr.x2) / 2
        cam_h = float((pose[0] + pose[1] @ self.camera.offset)[2]) - self.ground_z
        person = tr.class_name in ('', 'person')     # vehicles (simulation): the ground ray only
        m = locate_person(self.camera, (tr.x1, tr.y1, tr.x2, tr.y2), pose[0], pose[1], self.ground_z,
                          msg.image_height, self.prm['person_height'], self.prm['person_height_std'],
                          self.prm['height_std'], math.radians(self.prm['attitude_std_deg']),
                          aspect_min=1.5 if person else math.inf,
                          head_drop=None if self.head_level is None or not person else cam_h - self.head_level)
        if m is None or (not person and m['source'] != 'ground'):
            return
        box_aspect = (tr.y2 - tr.y1) / max(tr.x2 - tr.x1, 1.0)
        if (m['source'] == 'fused' and box_aspect >= self.prm['calib_aspect_min']
                and m['s_head'] is not None and m['s_head'] < -0.02):
            # full body in view, standing (not crouching), both range cues agree: where the head is
            # (in the drone's height frame, so a baro offset cancels) for the frames without feet
            level = m['h'] + m['s_head'] * m['range']
            self.head_level = level if self.head_level is None else 0.9 * self.head_level + 0.1 * level
        if m['source'] == 'head' and self.head_level is None:
            # feet below the image (person close, or the drone pitching nose-up) and the head height
            # not calibrated from a full-body frame yet: the head-plane range scales with
            # height - person_height and a baro error throws it off by metres at a few metres up,
            # possibly too far (approach). Keep the bearing only; the estimate coasts, then SEARCH.
            self.image_bearing = wrap(yaw_of(pose[1]) + self.camera.bearing_error(u))
            self.image_bearing_t = self.now()
            return
        m['t'], m['box_h'] = t, tr.y2 - tr.y1
        self.meas = m
        if m['source'] == 'closer':
            cues = ', '.join(f'{k} {m[x]:.1f} m' for k, x in (('feet', 'r_ground'), ('size', 'r_size'))
                             if m[x] is not None)
            self.get_logger().warn(f'range cues disagree ({cues}): using {m["range"]:.1f} m',
                                   throttle_duration_sec=5.0)
        self.estimator.update(m['xy'], m['range'], t, max(m['std'], 0.3))
        self.last_target_seen = t
        self.last_target_rx = self.now()
        self.image_bearing = wrap(yaw_of(pose[1]) + self.camera.bearing_error(u))
        self.image_bearing_t = self.now()

    def on_command(self, req, res):
        cmd, val = req.command.strip().lower(), req.value.strip()
        res.success, res.message = True, ''
        try:
            if cmd in ('arm', 'disarm'):
                if self.fsm != 'LANDED':
                    raise ValueError(f'{cmd} only on the ground (now {self.fsm})')
                if cmd == 'disarm' and not self._on_ground():      # LANDED also means "flown by the RC pilot"
                    raise ValueError('disarm only on the ground: land with the RC first')
                if not self.arming.service_is_ready():
                    raise ValueError('arming service not available')
                fut = self.arming.call_async(CommandBool.Request(value=cmd == 'arm'))
                fut.add_done_callback(lambda f, c=cmd: self._arm_done(f, c))
                res.message = f'{cmd} requested - watch ARMED / disarmed in the status line'
                self.get_logger().info(res.message)
                return res
            elif cmd == 'takeoff':
                if self.fsm not in ('LANDED', 'PILOT'):
                    raise ValueError(f'cannot take off from {self.fsm}')
                if self.mav_state.armed:
                    raise ValueError('already armed / flying: lock a person and press TRACK')
                self.fp.altitude = self.ground_z + self.prm['altitude']
                self.takeoff_armed = False
                self._enter('TAKEOFF')
            elif cmd == 'track':
                self._start_tracking()
            elif cmd == 'land':
                self._enter('LANDING')
            elif cmd == 'hover':
                if not self.mav_state.armed:
                    raise ValueError('not armed')
                self.follow_enabled = False
                self._enter('HOVER')
            elif cmd == 'follow_mode':
                if val not in ('behind', 'hold_bearing', 'orbit'):
                    raise ValueError('mode must be behind | hold_bearing | orbit')
                self.fp.mode = val
                self.controller.reset(self.controller.bearing)
            elif cmd == 'distance':
                self.fp.distance = 0.0 if val == 'auto' else float(val)   # min_distance applies
            elif cmd == 'altitude':
                alt = max(self.min_height, float(val))          # above the ground
                d_min = self._safe_min_distance(self.ground_z + alt)
                if d_min > self.prm['track_distance_max']:
                    raise ValueError(f'{alt:.1f} m is too high for the camera to keep the person in view')
                self.fp.altitude, self.fp.min_distance = self.ground_z + alt, d_min
                self.hold_z = self.fp.altitude
            elif cmd in ('move', 'yaw'):
                if self.fsm != 'HOVER' or self.hold_xy is None:
                    raise ValueError('move/yaw only while hovering (press h to stop following)')
                if cmd == 'move':
                    fwd, left = (float(x) for x in val.split())
                    c, s_ = math.cos(self.hold_yaw), math.sin(self.hold_yaw)
                    self.hold_xy = self.hold_xy + np.array([c * fwd - s_ * left, s_ * fwd + c * left])
                else:
                    self.hold_yaw = wrap(self.hold_yaw + math.radians(float(val)))
            elif cmd == 'orbit_rate':
                self.fp.orbit_rate = math.radians(float(val))
            else:
                raise ValueError(f'unknown command "{cmd}"')
            res.message = f'{cmd} {val}'.strip()
        except ValueError as e:
            res.success, res.message = False, str(e)
        self.get_logger().info(('ok: ' if res.success else 'rejected: ') + res.message)
        return res

    def _start_tracking(self):
        """Follow the locked person from where the drone is: same height, same (safe) distance."""
        if self.fsm not in ('LANDED', 'PILOT', 'HOVER'):
            raise ValueError(f'cannot start tracking from {self.fsm}')
        if not self.mav_state.armed or self.pose is None:
            raise ValueError('the drone is not flying: take off with the RC first')
        if self.target_status != TargetState.TRACKING or not self.estimator.valid:
            raise ValueError('lock a person first (click them; their box turns red)')
        # Fresh = a measurement arrived within 0.5 s. Not "captured within 0.5 s": the frame's capture
        # time is already older by the video delay (~0.3-0.6 s through the platform's server), which
        # used to refuse every start there.
        if self.now() - self.last_target_rx > 0.5:
            raise ValueError('no fresh position of the person (feet and head out of view, or video stalled)')
        p = self.pose[0]
        if p[2] - self.ground_z < self.min_height:
            raise ValueError(f'fly higher than {self.min_height:.1f} m first (now {p[2] - self.ground_z:.1f} m)')
        tp, _ = self.estimator.state_at(self.now())
        d_now = float(np.hypot(*(tp - p[:2])))
        d_min = self._safe_min_distance(p[2])
        d_max = self.prm['track_distance_max']
        if d_min > d_max:
            raise ValueError(f'too high for the camera to keep the person in view: go below '
                             f'{(p[2] - self.ground_z) * d_max / d_min:.1f} m')
        self.fp.altitude = self.hold_z = float(p[2])
        self.fp.min_distance = d_min
        self.fp.distance = float(np.clip(d_now, d_min, d_max))
        self.controller.reset()
        self.follow_enabled = True
        src = self.meas['source'] if self.meas else '-'
        self.get_logger().info(f'track: height {self.fp.altitude - self.ground_z:.1f} m above the ground'
                               f'{"" if self.ground_known else " (ground unknown: started in flight)"}, '
                               f'distance {self.fp.distance:.1f} m (person at {d_now:.1f} m, {src})')
        if self.fsm != 'HOVER':                  # HOVER is already in OFFBOARD: it follows on the next tick
            self._enter('ENGAGE')

    def _on_ground(self):
        """Disarmed, or armed but still at the take-off height on a fresh pose."""
        if not self.mav_state.armed:
            return True
        return (self.ground_known and self.pose is not None and self.now() - self.pose_t < 0.5
                and self.pose[0][2] - self.ground_z < 0.3)

    def _safe_min_distance(self, altitude):
        """Closest stand-off: outside the keep-out zone, and the person's feet in the fixed camera's view."""
        d_min = self.prm['standoff_min'] or self.prm['keepout_soft'] + 2.0
        d_min = max(d_min, self.prm['keepout_soft'] + 0.5)
        if self.camera is not None:          # feet above the bottom edge of the image, with a margin
            bottom = self.camera.bottom_depression() - math.radians(self.prm['feet_margin_deg'])
            if bottom > 0.05:
                d_min = max(d_min, (altitude - self.ground_z) / math.tan(bottom))
        return float(d_min)

    def _arm_done(self, future, cmd):
        try:
            ok = future.result().success
        except Exception as e:  # noqa: BLE001 - log any service failure
            ok, cmd = False, f'{cmd} ({e!r})'
        if not ok:
            self.get_logger().warn(f'{cmd} was not sent to the flight controller')

    # ------------------------------------------------------------------ state machine

    def _enter(self, state):
        if state == self.fsm:
            return
        self.get_logger().info(f'{self.fsm} -> {state}')
        if state in ('HOVER', 'TAKEOFF', 'ENGAGE', 'SEARCH'):
            if self.pose is not None:
                self.hold_xy, self.hold_yaw = self.pose[0][:2].copy(), self.pose[2]
            else:                                # set from the first pose (_hold)
                self.hold_xy = None
        if state in ('HOVER', 'ENGAGE'):         # hold the height we are at, not a configured one
            self.hold_z = None if self.pose is None else float(self.pose[0][2])
        if state in ENGAGING:
            self.offboard_seen, self.offboard_requested, self.takeoff_t = False, False, self.now()
        if state in ('LANDED', 'PILOT', 'LANDING', 'DISCONNECTED'):
            self.follow_enabled = False
        if state == 'FOLLOW':
            self.controller.reset()
        if state == 'LANDING':
            self._call(self.set_mode, SetMode.Request(custom_mode='AUTO.LAND'))
        self.fsm = state

    def tick(self):
        now_m = time.monotonic()
        dt, self.last_tick = now_m - self.last_tick, now_m
        st = self.mav_state

        if not st.connected:
            self.fsm, self.follow_enabled = 'DISCONNECTED', False
            self._publish_status()
            return
        if self.fsm == 'DISCONNECTED':
            self._send_px4_params()
            self._enter('HOVER' if st.armed and st.mode == 'OFFBOARD' else 'LANDED')
        if self.fsm in ENGAGING:
            if st.mode == 'OFFBOARD':
                self.offboard_seen = True
            elif not self.offboard_seen and self.now() - self.takeoff_t > self.prm['takeoff_timeout']:
                self.get_logger().warn(f'OFFBOARD not reached in {self.prm["takeoff_timeout"]:.0f} s: '
                                       'takeoff / engage abandoned')
                self._enter('PILOT' if st.armed else 'LANDED')
        if (self.fsm in AIRBORNE and st.armed and st.mode != 'OFFBOARD'
                and (self.fsm not in ENGAGING or self.offboard_seen)):
            self.get_logger().warn(f'pilot switched to {st.mode}: releasing control')
            self._enter('PILOT')
        if self.fsm == 'LANDING' and not st.armed:
            self._enter('LANDED')
        if self.fsm == 'TAKEOFF':
            if st.armed:
                self.takeoff_armed = True
            elif self.takeoff_armed:                 # disarmed after arming (kill switch): never re-arm
                self.get_logger().warn('drone disarmed during take-off: stopping')
                self._enter('LANDED')
        if self.fsm in ('ENGAGE', 'HOVER', 'FOLLOW', 'SEARCH') and not st.armed:
            self.get_logger().warn('drone disarmed: stopping')
            self._enter('LANDED')

        # mode / arming transitions above need no pose; everything below flies on it
        if self.pose is None:
            self._publish_status()
            return
        pt = self.prm['pose_timeout']
        if pt > 0 and self.now() - self.pose_t > pt:
            if self.fsm in AIRBORNE:
                self.get_logger().warn(f'no drone pose for {self.now() - self.pose_t:.1f} s: zero velocity',
                                       throttle_duration_sec=2.0)
            self._send(0.0, 0.0, 0.0, 0.0, keepout=False)
            self._publish_status()
            return

        t = self.now()
        tt = self.prm['target_timeout']
        frames_ok = self.last_frame_t is not None and t - self.last_frame_t < 0.5
        if (tt > 0 and frames_ok and self.target_msg_t is not None and t - self.target_msg_t > tt
                and self.target_status != TargetState.NONE):     # video arrives, perception silent
            self.get_logger().warn(f'no target message for {t - self.target_msg_t:.1f} s (perception stopped?):'
                                   ' lock dropped')
            self.target_status = TargetState.NONE
            self.estimator.reset()
            self.follow_enabled = False
        target_fresh = self.estimator.valid and t - self.last_target_seen < self.prm['coast_time']
        vt = self.prm['video_timeout']
        video_ok = vt <= 0 or (self.last_frame_t is not None and t - self.last_frame_t < vt)
        if not video_ok and self.fsm in ('FOLLOW', 'SEARCH'):
            self.get_logger().warn('camera video lost: holding position')
            self._enter('HOVER')

        if self.fsm == 'TAKEOFF':
            self._ensure_offboard_and_armed()
            self._hold(dt, climb=True)
            if self.offboard_seen and abs(self.pose[0][2] - self.fp.altitude) < 0.5:
                self._enter('HOVER')
        elif self.fsm == 'ENGAGE':
            if not self.offboard_requested:      # once: a retry could undo the RC pilot's switch
                self.offboard_requested = True   # before its mode reached us; never arms
                self._call(self.set_mode, SetMode.Request(custom_mode='OFFBOARD'))
            self._hold(dt)
            if self.offboard_seen:
                self._enter('FOLLOW' if self.target_status == TargetState.TRACKING and target_fresh
                            and video_ok else 'HOVER')
        elif self.fsm == 'HOVER':
            self._hold(dt)
            if self.follow_enabled and self.target_status == TargetState.TRACKING and target_fresh and video_ok:
                self._enter('FOLLOW')
        elif self.fsm == 'FOLLOW':
            if self.target_status == TargetState.NONE or not self.follow_enabled:
                self._enter('HOVER')
                self._hold(dt)
            elif not target_fresh:
                self._enter('SEARCH')
                self._search(dt)
            else:
                self._follow(dt, t)
        elif self.fsm == 'SEARCH':
            if self.target_status == TargetState.NONE or not self.follow_enabled:
                self._enter('HOVER')
                self._hold(dt)
            elif self.target_status == TargetState.TRACKING and target_fresh:
                self._enter('FOLLOW')
                self._follow(dt, t)
            else:
                self._search(dt)
        else:
            # LANDED / LANDING / PILOT: keep a neutral setpoint stream so offboard can engage later
            self._send(0.0, 0.0, 0.0, 0.0)
        self._publish_status()
        self._record()

    # ------------------------------------------------------------------ behaviours

    def _hold(self, dt, climb=False):
        """Hold hover point (+ climb during takeoff) with a P loop on position."""
        p, _, yaw = self.pose
        if self.hold_xy is None:
            self.hold_xy, self.hold_yaw = p[:2].copy(), yaw
        e = self.hold_xy - p[:2]
        v = 0.8 * e
        if climb:
            z_des = self.fp.altitude
        else:
            if self.hold_z is None:
                self.hold_z = float(p[2])
            z_des = self.hold_z
        vz = float(np.clip(0.8 * (z_des - p[2]), -self.fp.v_max_z, 1.5 if climb else self.fp.v_max_z))
        yaw_rate = float(np.clip(1.0 * wrap(self.hold_yaw - yaw), -0.5, 0.5))
        self._send(v[0], v[1], vz, yaw_rate)

    def _follow(self, dt, t):
        p, _, yaw = self.pose
        tp, tv = self.estimator.state_at(t)
        # target bearing seen in the last image (world frame, so the drone's own turn since the
        # frame was captured is taken out); fresh = received within 0.3 s
        img_err = (wrap(self.image_bearing - yaw)
                   if self.image_bearing is not None and t - self.image_bearing_t < 0.3 else None)
        vx, vy, vz, yaw_rate, _ = self.controller.compute(dt, p, yaw, tp, tv, img_err)
        self._send(vx, vy, vz, yaw_rate)

    def _search(self, dt):
        """Hover and turn toward where the target was predicted to go, then sweep."""
        p, _, yaw = self.pose
        e = self.hold_xy - p[:2]
        v = 0.8 * e
        vz = float(np.clip(0.8 * (self.fp.altitude - p[2]), -self.fp.v_max_z, self.fp.v_max_z))
        rate = math.radians(self.prm['search_yaw_rate_deg'])
        if self.estimator.valid:
            tp, _ = self.estimator.state_at(min(self.now(), self.last_target_seen + 5.0))
            err = wrap(math.atan2(tp[1] - p[1], tp[0] - p[0]) - yaw)
            yaw_rate = float(np.clip(1.5 * err, -rate, rate)) if abs(err) > 0.2 else self.search_dir * rate * 0.5
        else:
            yaw_rate = self.search_dir * rate
        self._send(v[0], v[1], vz, yaw_rate)

    # ------------------------------------------------------------------ MAVROS helpers

    def _send(self, vx, vy, vz, yaw_rate, keepout=True):
        t = self.now()
        if self.fsm in AIRBORNE and self.pose is not None:
            vx, vy = fence((vx, vy), self.pose[0][:2], self.fp.geofence_radius)
        # keep-out last: backing away from the person beats the geofence margin
        if (keepout and self.fsm in AIRBORNE and self.pose is not None and self.estimator.valid
                and t - self.last_target_seen < self.prm['coast_time']):
            tp, _ = self.estimator.state_at(min(t, self.last_target_seen + self.prm['coast_time']))
            v, zone = keep_out((vx, vy), self.pose[0][:2], tp, self.prm['keepout_soft'],
                               self.prm['keepout_hard'], self.fp.v_max_xy, self.prm['approach_decel'],
                               self.prm['brake_delay'])
            if zone != self.keepout_zone:
                if zone == 'clear':                          # rclpy: one severity per call site
                    self.get_logger().info('keep-out: clear')
                else:
                    self.get_logger().warn(f'keep-out: {zone}')
                self.keepout_zone = zone
            vx, vy = v
            if zone == 'hard' and self.pose[0][2] < self.fp.altitude + 3.0:
                vz = max(vz, 0.5)                # climb, at most 3 m above the follow height
        if self.fsm in AIRBORNE and self.pose is not None:
            v = np.array([vx, vy], float)
            n = float(np.linalg.norm(v))
            if n > self.fp.v_max_xy:
                v *= self.fp.v_max_xy / n
            vx, vy = v
        self.cmd = (float(vx), float(vy), float(vz), float(yaw_rate))
        sp = PositionTarget()
        sp.header.stamp = self.get_clock().now().to_msg()
        sp.coordinate_frame = PositionTarget.FRAME_LOCAL_NED      # MAVROS converts from ENU
        sp.type_mask = TYPE_MASK_VEL_YAWRATE
        sp.velocity.x, sp.velocity.y, sp.velocity.z = float(vx), float(vy), float(vz)
        sp.yaw_rate = float(yaw_rate)
        self.sp_pub.publish(sp)

    def _call(self, client, req):
        if client.service_is_ready():
            client.call_async(req)
        else:
            self.get_logger().warn(f'service {client.srv_name} not available')

    def _ensure_offboard_and_armed(self):
        now = time.monotonic()
        if now - self.last_request < 1.0:
            return
        self.last_request = now
        if self.mav_state.mode != 'OFFBOARD':
            self._call(self.set_mode, SetMode.Request(custom_mode='OFFBOARD'))
        elif not self.mav_state.armed:
            self._call(self.arming, CommandBool.Request(value=True))

    def _send_px4_params(self):
        """Apply simulation-friendly PX4 parameters ("NAME=VALUE" list) once per connection."""
        if self.params_sent:
            return
        self.params_sent = True
        if not any('=' in item for item in self.prm['px4_params']):
            return
        if not self.param_set.wait_for_service(timeout_sec=2.0):
            self.get_logger().warn('/mavros/param/set unavailable: PX4 parameters not applied')
            return
        for item in self.prm['px4_params']:
            if '=' not in item:
                continue
            name, val = (s.strip() for s in item.split('=', 1))
            pv = ParameterValue()
            if '.' in val:
                pv.type, pv.double_value = ParameterType.PARAMETER_DOUBLE, float(val)
            else:
                pv.type, pv.integer_value = ParameterType.PARAMETER_INTEGER, int(val)
            self.param_set.call_async(ParamSetV2.Request(force_set=True, param_id=name, value=pv))
            self.get_logger().info(f'PX4 param {name} = {val}')

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    REC_FIELDS = ('t', 'state', 'mode', 'armed', 'x', 'y', 'height', 'yaw_deg', 'target', 'tx', 'ty', 'tvx',
                  'tvy', 'distance', 'standoff', 'meas_age', 'source', 'r_ground', 'r_size', 'r_used',
                  'r_std', 'box_h', 'keepout', 'vx', 'vy', 'vz', 'yaw_rate_deg')

    def _record(self):
        """Flight recorder: one CSV row every 0.1 s while armed (`record_dir`), for after-flight review."""
        if not self.prm['record_dir'] or not self.mav_state.armed or self.pose is None:
            return
        t = self.now()
        if t - self.rec_t < 0.1:
            return
        self.rec_t = t
        if self.rec is None:
            try:
                d = os.path.expanduser(self.prm['record_dir'])
                os.makedirs(d, exist_ok=True)
                path = os.path.join(d, time.strftime('flight_%Y%m%d_%H%M%S.csv'))
                self.rec = open(path, 'w', buffering=1)
                self.rec.write(','.join(self.REC_FIELDS) + '\n')
                self.get_logger().info(f'flight recorder: {path}')
            except OSError as e:
                self.get_logger().warn(f'flight recorder off: {e}')
                self.prm['record_dir'] = ''
                return
        p, _, yaw = self.pose
        tp = tv = (math.nan, math.nan)
        dist = math.nan
        if self.estimator.valid:
            tp, tv = self.estimator.state_at(min(t, self.last_target_seen + self.prm['coast_time']))
            dist = float(np.hypot(*(tp - p[:2])))
        m = self.meas or {}
        f = lambda v: '' if v is None else f'{v:.3f}'      # noqa: E731
        row = (f'{t:.2f}', self.fsm, self.mav_state.mode, int(self.mav_state.armed), f(p[0]), f(p[1]),
               f(p[2] - self.ground_z), f(math.degrees(yaw)), self.target_status, f(tp[0]), f(tp[1]),
               f(tv[0]), f(tv[1]), f(dist), f(self.controller.standoff_distance()),
               f(t - m['t']) if m else '', m.get('source', ''), f(m.get('r_ground')), f(m.get('r_size')),
               f(m.get('range')), f(m.get('std')), f(m.get('box_h')), self.keepout_zone,
               *(f(v) for v in self.cmd[:3]), f(math.degrees(self.cmd[3])))
        try:
            self.rec.write(','.join(str(v) for v in row) + '\n')
        except (OSError, ValueError) as e:       # disk full, USB stick pulled: never stop the control loop
            self.get_logger().warn(f'flight recorder off: {e}')
            self.prm['record_dir'], self.rec = '', None

    def _publish_status(self):
        s = FollowStatus()
        s.header.stamp = self.get_clock().now().to_msg()
        s.header.frame_id = 'map'
        s.flight_state = self.fsm
        s.follow_mode = self.fp.mode
        s.connected = self.mav_state.connected
        s.armed = self.mav_state.armed
        s.offboard = self.mav_state.mode == 'OFFBOARD'
        s.desired_altitude = float(self.fp.altitude - self.ground_z)       # above the ground
        s.desired_distance = float(self.controller.standoff_distance())
        if self.pose is not None:
            p, _, yaw = self.pose
            s.drone_position.x, s.drone_position.y = float(p[0]), float(p[1])
            s.drone_position.z = float(p[2] - self.ground_z)                # above the ground
            s.drone_yaw = float(yaw)
        if self.estimator.valid:
            # do not extrapolate a lost target further than the coast horizon
            tp, tv = self.estimator.state_at(min(self.now(), self.last_target_seen + self.prm['coast_time']))
            s.target_valid = True
            s.target_position.x, s.target_position.y = float(tp[0]), float(tp[1])
            s.target_velocity.x, s.target_velocity.y = float(tv[0]), float(tv[1])
            if self.pose is not None:
                s.target_distance = float(np.hypot(*(tp - self.pose[0][:2])))
            ps = PoseStamped()
            ps.header = s.header
            ps.pose.position.x, ps.pose.position.y = float(tp[0]), float(tp[1])
            ps.pose.orientation.w = 1.0
            self.target_pose_pub.publish(ps)
        self.status_pub.publish(s)


def main():
    rclpy.init()
    node = FollowNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
