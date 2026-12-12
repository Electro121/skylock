"""Intelis Fleet Management System -> the MAVROS interface the follow node uses (in place of bridge_link).

bridge_link signed in to the ground-station bridge directly (Tailscale + operator key). With the fleet
platform the drone is reached through the platform's server instead, over the connection the ground
station already keeps open, and the platform's rules apply: only the person in control on the website
can lock a person or start follow, and the drone accepts this node's setpoints only while that person's
follow is on. The ROS side is the same as bridge_link, so follow_node and perception run unchanged:

  Publishes   /mavros/state                 connected / armed / mode (the platform's vehicle state)
              /mavros/local_position/pose   ENU pose (the bridge's LOCAL_POSITION_NED + ATTITUDE)
  Subscribes  /mavros/setpoint_raw/local    velocity + yaw-rate setpoints -> platform (NED)
              tracking/tracks               boxes and ids        -> the website draws them over the video
              tracking/target               the locked person    -> the website (red box, Lost / Locked)
              follow/status                 the follow state     -> the website (Follow panel)
  Services    /mavros/set_mode              OFFBOARD -> track_offboard, AUTO.LOITER -> track_release,
                                            AUTO.LAND -> land, AUTO.RTL -> rtl (each only while following)
              /mavros/cmd/arming            refused: arm and take off from the website
  Calls       tracking/lock, follow/command when the website asks (lock a person, track, hover, settings)

The platform's server is on this computer (ws://127.0.0.1:8000); the secret comes from the environment
(VISION_SECRET, as in the server's .env), never from parameters. With passive:=true nothing is ever sent
toward the drone: state and pose are read and the website still shows the boxes.
"""
import asyncio
import json
import os
import threading
import time

import rclpy
from geometry_msgs.msg import PoseStamped
from mavros_msgs.msg import PositionTarget, State
from mavros_msgs.srv import CommandBool, SetMode
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from tracker_interfaces.msg import FollowStatus, TargetState, TrackArray
from tracker_interfaces.srv import Command, LockTarget
import websockets

from tracker_hw.frames import enu_velocity_to_ned, euler_ned_to_enu_quat, mavros_mode, ned_to_enu

SET_MODE_CMDS = {'OFFBOARD': 'track_offboard', 'AUTO.LOITER': 'track_release',
                 'AUTO.LAND': 'land', 'AUTO.RTL': 'rtl'}
TARGET_STATUS = {TargetState.NONE: 'none', TargetState.TRACKING: 'locked', TargetState.LOST: 'lost'}


class PlatformLink(Node):
    def __init__(self):
        super().__init__('platform_link')
        p = self.declare_parameters('', [
            ('url', 'ws://127.0.0.1:8000/api/internal/vision/'),
            ('secret_env', 'VISION_SECRET'),
            ('aircraft_id', ''),
            ('camera_id', ''),                  # which of its cameras (set by skylock_service.py)
            ('passive', False),                 # observe only: never send a setpoint or mode toward the drone
            ('stale_after', 3.0),               # [s] heartbeat age -> reported as disconnected
            ('tracks_max_hz', 15.0),
        ])
        self.prm = {x.name: x.value for x in p}
        self.secret = os.environ.get(self.prm['secret_env'], '')
        if not self.secret:
            self.get_logger().error(f'${self.prm["secret_env"]} is not set: cannot connect to the platform')
        if not self.prm['aircraft_id']:
            self.get_logger().error('aircraft_id is not set')

        self.state_pub = self.create_publisher(State, '/mavros/state', 10)
        self.pose_pub = self.create_publisher(PoseStamped, '/mavros/local_position/pose', qos_profile_sensor_data)
        self.create_subscription(PositionTarget, '/mavros/setpoint_raw/local', self.on_setpoint, 10)
        self.create_subscription(TrackArray, 'tracking/tracks', self.on_tracks, 5)
        self.create_subscription(TargetState, 'tracking/target', self.on_target, 5)
        self.create_subscription(FollowStatus, 'follow/status', self.on_follow_status, 5)
        self.create_service(SetMode, '/mavros/set_mode', self.on_set_mode)
        self.create_service(CommandBool, '/mavros/cmd/arming', self.on_arming)
        self.lock_cli = self.create_client(LockTarget, 'tracking/lock')
        self.cmd_cli = self.create_client(Command, 'follow/command')

        self.vehicle, self.vehicle_at = {}, 0.0
        self.target = None                      # last tracking/target, sent with the next tracks
        self.last_tracks = 0.0
        self.last_status = None
        self.ws, self.loop, self.connected = None, None, False
        self.sp_text, self.sp_sending = None, False     # newest unsent setpoint (event loop thread)
        self.last_warn = {}
        self.create_timer(0.1, self.publish_state)
        threading.Thread(target=self._ws_thread, daemon=True).start()

    # ------------------------------------------------------------------ ROS -> platform

    def on_setpoint(self, sp):
        if sp.type_mask & PositionTarget.IGNORE_VX:
            self._warn_once('mask', 'only velocity setpoints are forwarded to the platform')
            return
        vx, vy, vz, wz = enu_velocity_to_ned(sp.velocity.x, sp.velocity.y, sp.velocity.z, sp.yaw_rate)
        if not self.prm['passive']:
            self._queue_setpoint({'type': 'setpoint', 'vx': vx, 'vy': vy, 'vz': vz, 'yaw_rate': wz})

    def on_set_mode(self, req, res):
        cmd = SET_MODE_CMDS.get(req.custom_mode)
        if cmd is None:
            self._warn_once('mode', f'mode {req.custom_mode} is not supported through the platform')
            res.mode_sent = False
        elif self.prm['passive']:
            self._warn_once('passive', 'passive mode: nothing is sent toward the drone', every=30.0)
            res.mode_sent = False
        else:
            res.mode_sent = self._send({'type': 'mode', 'cmd': cmd})
        return res

    def on_arming(self, req, res):
        self._warn_once('arm', 'arming from the tracker is disabled: arm and take off from the website')
        res.success = False
        return res

    def on_target(self, msg):
        tr = msg.track
        self.target = {'status': TARGET_STATUS.get(msg.status, 'none'), 'track_id': int(msg.track_id),
                       'lost_for': round(float(msg.lost_for), 1),
                       'box': None if msg.status == TargetState.NONE else
                       [round(tr.x1, 1), round(tr.y1, 1), round(tr.x2, 1), round(tr.y2, 1)]}

    def on_tracks(self, msg):
        now = time.monotonic()
        if now - self.last_tracks < 1.0 / self.prm['tracks_max_hz']:
            return
        self.last_tracks = now
        self._send({'type': 'tracks', 'w': int(msg.image_width), 'h': int(msg.image_height),
                    'tracks': [{'id': int(t.id), 'cls': t.class_name, 'score': round(float(t.score), 2),
                                'x1': round(t.x1, 1), 'y1': round(t.y1, 1), 'x2': round(t.x2, 1),
                                'y2': round(t.y2, 1), 'state': int(t.state)} for t in msg.tracks],
                    'target': self.target})

    def on_follow_status(self, msg):
        st = {'type': 'follow_status', 'fsm': msg.flight_state, 'mode': msg.follow_mode,
              'distance': round(float(msg.target_distance), 1) if msg.target_valid else None,
              'desired_distance': round(float(msg.desired_distance), 1),
              'desired_altitude': round(float(msg.desired_altitude), 1),
              'target_valid': bool(msg.target_valid), 'offboard': bool(msg.offboard)}
        key = json.dumps(st, sort_keys=True)
        if key != self.last_status:             # changes only (it is published at 20 Hz)
            self.last_status = key
            self._send(st)

    # ------------------------------------------------------------------ platform -> ROS

    def publish_state(self):
        v = self.vehicle
        s = State()
        s.header.stamp = self.get_clock().now().to_msg()
        hb_age = v.get('hb_age')
        s.connected = (self.connected and (v.get('link') or {}).get('state') == 'connected'
                       and hb_age is not None and hb_age < self.prm['stale_after']
                       and time.monotonic() - self.vehicle_at < self.prm['stale_after'])
        s.armed = bool(v.get('armed'))
        s.mode = mavros_mode(v.get('mode'))
        s.guided = s.mode.startswith('AUTO') or s.mode == 'OFFBOARD'
        s.manual_input = bool(v.get('rc'))
        self.state_pub.publish(s)

    def on_pose(self, m):
        if any(m.get(k) is None for k in ('x', 'y', 'z', 'roll', 'pitch', 'yaw')):
            return
        ps = PoseStamped()
        ps.header.stamp = self.get_clock().now().to_msg()      # arrival, same clock as camera frames
        ps.header.frame_id = 'map'
        ps.pose.position.x, ps.pose.position.y, ps.pose.position.z = ned_to_enu(m['x'], m['y'], m['z'])
        q = euler_ned_to_enu_quat(m['roll'], m['pitch'], m['yaw'])
        ps.pose.orientation.x, ps.pose.orientation.y, ps.pose.orientation.z, ps.pose.orientation.w = q
        self.pose_pub.publish(ps)

    def _call(self, client, request, req_id):
        """Call a ROS service for the website and send back the answer (from the ROS executor thread)."""
        if not client.service_is_ready():
            self._send({'type': 'result', 'req': req_id, 'success': False,
                        'message': 'the tracker is still starting, try again in a moment'})
            return
        fut = client.call_async(request)

        def done(f):
            try:
                r = f.result()
                ok, text = bool(r.success), r.message
            except Exception as e:  # noqa: BLE001 - any service failure goes back to the website
                ok, text = False, repr(e)
            self._send({'type': 'result', 'req': req_id, 'success': ok, 'message': text})
        fut.add_done_callback(done)

    def _on_message(self, m):
        t = m.get('type')
        if t == 'pose':
            self.on_pose(m)
        elif t == 'state':
            self.vehicle, self.vehicle_at = m, time.monotonic()
        elif t == 'lock':
            self._call(self.lock_cli, LockTarget.Request(track_id=int(m.get('track_id', -1))), m.get('req'))
        elif t == 'command':
            self._call(self.cmd_cli, Command.Request(command=str(m.get('command', '')),
                                                     value=str(m.get('value', ''))), m.get('req'))
        elif t == 'hello':
            self.get_logger().info(f'connected to the platform for {m.get("aircraft")}')

    def _warn_once(self, key, text, every=5.0):
        now = time.monotonic()
        if now - self.last_warn.get(key, -every) >= every:
            self.last_warn[key] = now
            self.get_logger().warn(text)

    # ------------------------------------------------------------------ WebSocket side

    def _send(self, obj):
        if not self.connected or self.ws is None or self.loop is None:
            return False
        asyncio.run_coroutine_threadsafe(self._send_async(json.dumps(obj)), self.loop)
        return True

    def _queue_setpoint(self, obj):
        if self.connected and self.loop is not None:
            self.loop.call_soon_threadsafe(self._set_newest, json.dumps(obj))

    def _set_newest(self, text):
        self.sp_text = text                     # replaces an older setpoint still waiting
        if not self.sp_sending:
            self.sp_sending = True
            self.loop.create_task(self._pump_setpoints())

    async def _pump_setpoints(self):
        try:
            while self.sp_text is not None:
                text, self.sp_text = self.sp_text, None
                await self._send_async(text)
        finally:
            self.sp_sending = False

    async def _send_async(self, text):
        try:
            await self.ws.send(text)
        except Exception:
            pass                                # the receive loop notices and reconnects

    def _ws_thread(self):
        self.loop = asyncio.new_event_loop()
        self.loop.run_until_complete(self._ws_main())

    async def _ws_main(self):
        url = self.prm['url'].rstrip('/') + '/' + self.secret
        shown = self.prm['url']
        while rclpy.ok():
            try:
                async with websockets.connect(url, open_timeout=10, ping_interval=5, ping_timeout=5,
                                              max_size=2 ** 20) as ws:
                    self.ws = ws
                    await ws.send(json.dumps({'type': 'hello', 'aircraft_id': self.prm['aircraft_id'],
                                              'camera_id': self.prm['camera_id']}))
                    self.connected = True
                    self.get_logger().info(f'connected to {shown}')
                    async for raw in ws:
                        try:
                            self._on_message(json.loads(raw))
                        except Exception as e:                  # a bad message must not drop the link
                            self._warn_once('msg', f'bad platform message: {e!r}')
            except Exception as e:
                self._warn_once('ws', f'platform connection: {e!r}; retrying')
            self.ws, self.connected = None, False
            await asyncio.sleep(2.0)


def main():
    rclpy.init()
    node = PlatformLink()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
