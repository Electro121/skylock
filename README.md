<h1 align="center">SkyLock</h1>
<h3 align="center">Latency-Robust Person Following with Offboard Perception</h3>

<p align="center"><b>Click a person in the drone's video, and the drone follows them.</b><br>
Real-time person tracking and following for a PX4 quadcopter: the neural network runs on a GPU server in the office while the drone flies in the field.</p>

<p align="center">
  <img alt="ROS 2" src="https://img.shields.io/badge/ROS%202-Jazzy%20%7C%20Humble-22314E?logo=ros">
  <img alt="PX4" src="https://img.shields.io/badge/PX4-Offboard-1f6feb">
  <img alt="YOLO11" src="https://img.shields.io/badge/YOLO11-Ultralytics-111111">
  <img alt="Tailscale" src="https://img.shields.io/badge/Link-Tailscale%20VPN-242424?logo=tailscale">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white">
</p>

<p align="center">
  <img src="media/skylock_demo.gif" width="720" alt="SkyLock on a real drone: the operator locks a person (red box) and the drone follows them across the site">
</p>
<p align="center"><sub>Real flight, sped up. The red box is the locked person; the drone holds 3.5 m altitude and flies behind them as they walk, turn and pass other people.<br>
<a href="https://github.com/promit7473/skylock/releases/tag/v1.0">Full video (42 s, 1284×880)</a></sub></p>

---

## The engineering problem

A detector good enough to hold a lock on a person from a moving drone (YOLO11-L at 960 px) needs a desktop GPU. That GPU was not on the drone and not in the field: it was an **RTX 5060 Ti in our office**. The drone talks by radio to a **field laptop**, and the field laptop reaches the office over the **internet**.

So one control loop spans three machines and two very different links:

```
camera ──radio──► field laptop ──internet (Tailscale)──► office GPU: perception + control
                                                                          │
   PX4 ◄──radio── field laptop ◄──internet (Tailscale)── velocity setpoints ┘
```

Detection was not the hard part. The hard part was keeping this loop **responsive and safe** when every hop adds delay and any hop can stall. A late frame shows where the person *was*; a late command is flown from where the drone *is now*. The system has to act on fresh data, know how old its data is, and fail to a hover, never to a stale command.

## System

<p align="center"><img src="media/skylock_pipeline.svg" width="100%" alt="SkyLock system: drone, field laptop, Tailscale VPN, and the perception and control loops on the office GPU server"></p>

| Machine | Hardware | Role |
|---|---|---|
| **Drone** | Pixhawk 6C (PX4), SIYI A8 mini camera (1280×720, 81° HFOV, fixed), SIYI HM30 air unit | flies; sends video and MAVLink over the HM30 radio |
| **Field laptop** | HM30 ground unit | relays video as RTSP (ffmpeg); runs the telemetry bridge (MAVLink ↔ WebSocket) that owns the flight controller |
| **Office GPU server** | RTX 5060 Ti, Ubuntu 24.04, ROS 2 Jazzy | receives video (MediaMTX), runs perception and control, sends setpoints back |

The field laptop and the office server share one **Tailscale** network (WireGuard). The server reaches the laptop at a stable private address from anywhere, with no port forwarding and with traffic encrypted both ways.

## Making it work end to end

Each design choice below answers one way a distributed loop goes wrong.

**1. Never process old video.** The camera node decodes the RTSP stream with ffmpeg and gives the tracker only the **newest frame**; nothing queues. After a network stall, ffmpeg decodes the backlog in a burst. Those frames arrive faster than the camera rate, are recognised as stale and **dropped**, not tracked late.

**2. Know when every frame was taken.** Each frame is stamped with its arrival time minus the video-link delay, so it carries its *capture* time. The drone's pose (≈7 Hz over the bridge) goes into a **pose buffer**, and each detection is geolocated with the pose the drone had *when the frame was captured*. Without this, a 0.25 s video delay at 4 m/s is a metre of error.

**3. Predict instead of chasing.** A constant-velocity Kalman filter tracks the person on the ground, and the guidance law feeds their velocity forward, so the drone keeps pace with the person instead of lagging a delayed measurement.

**4. Never queue commands.** Setpoints travel to the field laptop as WebSocket messages over Tailscale. On a slow link only the **newest** setpoint waits to be sent; older ones are discarded. The bridge clamps every setpoint to its own speed limit.

**5. A watchdog at every hop.**

| If this happens | The system does this |
|---|---|
| no video frame for 1 s | drone hovers |
| locked person unseen for 5 s | lock released, drone hovers |
| no setpoint at the bridge for 0.5 s | bridge commands hover, then Hold |
| pilot flips the RC mode switch | tracker stops commanding and never takes control back by itself |

**6. One controller for simulation and flight.** On the real drone, `bridge_link` stands in for MAVROS (same topics and services), so the follow controller tuned in the Gazebo simulation flies the real drone unchanged. With `passive:=true` the system reads state and draws everything but never sends a command; every new setup was checked this way before a live flight.

### Latency budget

| Stage | Time | Source |
|---|---|---|
| Perception: detect + ego-motion + track | **25.2 ms** median, 26.2 ms p95 | measured, 300 frames, RTX 5060 Ti |
| Perception rate in flight | **36–38 Hz** | logged live by the operator console |
| Camera stream at the server | 29–30 fps | logged by the camera node in flight |
| Control loop | 50 ms period (20 Hz) | configured |
| Command round trip, server → drone → server | **0.23 s** | measured with an ARM command, 27 Oct 2026 |
| Video, camera → server | ≈0.25 s | link-delay setting used for timestamp compensation |

Perception runs faster than the 30 fps camera, so the GPU is never the bottleneck. The dominant delay is the radio-plus-internet path. That is why the design spends its effort on timestamps, prediction and watchdogs rather than on a faster detector.

## Perception

| Stage | Method | Time per frame |
|---|---|---|
| Detect | YOLO11-L, people only, 960 px input | 17.1 ms |
| Ego-motion | Lucas–Kanade optical flow + RANSAC similarity, so the drone's own motion is not mistaken for the person moving | 8.1 ms |
| Track | ByteTrack-style: Kalman filter per person, two-stage Hungarian matching; keeps IDs through partial occlusion | 0.03 ms |
| Lock & re-ID | colour model of the locked person + size, position and timing gates to re-acquire them after an occlusion | not timed separately |

## Range to the person and the safety distance

<p align="center"><img src="media/skylock_range_safety.svg" width="100%" alt="Range geometry from the feet ray and the apparent size, the fusion rule, and the keep-out zones with the braking envelope"></p>

The camera is fixed and level, so at 3–4 m altitude a person's feet are only 10–25° below the horizon. There, one degree of pitch error moves the feet-ray range by metres. The range therefore comes from **two independent cues** (panel a):

$$r_{\mathrm{feet}} = \frac{h}{\tan\delta_{\mathrm{feet}}} \qquad\qquad r_{\mathrm{size}} = \frac{H}{\tan\delta_{\mathrm{feet}} - \tan\delta_{\mathrm{head}}}$$

$r_{\mathrm{feet}}$ uses the drone's height $h$; $r_{\mathrm{size}}$ uses the person's height $H$ (1.7 m) and is independent of $h$ and nearly of pitch, because both rays tilt together. The two are combined by inverse-variance weighting. If they disagree by more than $3\sigma$ (someone crouching or half hidden makes $r_{\mathrm{size}}$ read too far), the **nearer** one is used, because overestimating the distance is the unsafe error (panel b).

The **safety filter** runs last, on every velocity command (panel c):

* **Soft zone, 4–6 m:** no motion toward the person; a back-off velocity grows toward the hard boundary.
* **Hard zone, < 4 m:** the drone only backs away and climbs.
* **Braking envelope, > 6 m:** the approach speed $v$ is capped so the drone can stop before the soft zone even after the full command delay $\tau$ at speed:

$$v\,\tau + \frac{v^2}{2a} \;\le\; d - d_{\mathrm{soft}}, \qquad a = 0.8\ \mathrm{m/s^2},\ \ \tau = 0.4\ \mathrm{s},\ \ d_{\mathrm{soft}} = 6\ \mathrm{m}$$

The closest follow distance is 7 m, minimum altitude 2.5 m, the geofence 50 m, and first flights were capped at 1.5 m/s.

## Control (20 Hz)

* **Target filter:** constant-velocity Kalman filter on the person's ground position, with a χ² gate against outlier detections.
* **Guidance:** holds a stand-off point behind (or around) the person with velocity feed-forward plus PI correction; yaw keeps them centred in the image.
* **Flight logic:** hover → follow → search after a short loss; lost video or pose → stop.

## Repository layout

```
skylock/
├── scripts/                setup_assets, build, run (simulation), run_real, stop, test
├── media/                  demo GIF and figures
└── src/
    ├── tracker_perception/ detector · camera motion · ByteTrack · target lock + re-ID
    ├── tracker_control/    range fusion · target filter · follow controller · safety filter
    ├── tracker_hw/         real drone I/O: RTSP camera node, telemetry bridge link, fleet platform link
    ├── tracker_ui/         operator console (click to lock, TRACK, HUD, mini-map)
    ├── tracker_sim/        Gazebo city, walking people, traffic, camera bridge
    ├── tracker_interfaces/ ROS 2 messages and services
    └── tracker_bringup/    launch files; every tunable lives in config/*.yaml
```

## Run it

**Simulation** (any Ubuntu PC): ROS 2 Humble or Jazzy with `mavros`, Gazebo Harmonic with its Python bindings, a built [PX4-Autopilot](https://github.com/PX4/PX4-Autopilot) (`make px4_sitl`), and `pip install ultralytics`.

```bash
scripts/setup_assets.sh   # once: models and YOLO weights (~150 MB), builds the city
scripts/build.sh
scripts/run.sh            # Gazebo + PX4 + perception + controller + operator console
```

In the **Drone Tracker** window: **TAKE OFF** → click a person → **TRACK**. **MODE** switches behind / hold bearing / orbit; **HOVER** releases; **LAND** finishes.

**Real drone:** start the video relay and the telemetry bridge on the field laptop, put both machines on the same Tailscale network, then on the GPU server:

```bash
GCS_TOKEN=<operator key> scripts/run_real.sh     # add passive:=true for a dry run
```

The RC safety pilot takes off and hovers; the operator locks a person and presses **TRACK**, which switches PX4 to Offboard. Every armed flight is logged to CSV at 10 Hz.

## Through the Intelis Fleet Management System

With the fleet platform, the website is the operator console and the drone is reached through the platform's server (no Tailscale, no operator key). Perception and the follow controller run unchanged; `platform_link` replaces `bridge_link` and the OpenCV console (same MAVROS topics and services).

**Normal use: the service.** Install once on the platform server, then nothing to start by hand:
```bash
scripts/build.sh
sudo scripts/install_service.sh          # systemd unit "skylock"; log: journalctl -u skylock -f
```
`scripts/skylock_service.py` connects to the platform and waits. When someone switches **Detect** on, the platform sends the drone and camera with the camera's view angle, tilt and delay, whether it is the PX4 SITL simulation, and the drone's Follow speed limit. The service measures the picture size from the stream (ffprobe), writes these to `log/platform_job.yaml` (loaded after `tracking.yaml`, `real.yaml`, `platform.yaml`) and starts `platform.launch.py`. Another camera or drone: restarted with the new settings. Detect off for 3 minutes: stopped. Extra launch arguments: `SKYLOCK_ARGS` in `/etc/skylock.env` (e.g. `weights:=… imgsz:=640`).

By hand (tests, one camera):
```bash
scripts/run_platform.sh <aircraft-id> passive:=true     # watch only: boxes on the website, nothing sent
scripts/run_platform.sh <aircraft-id>                    # flight: lock and follow from the website
```

`VISION_SECRET` comes from the platform's `infra/.env`. The platform only lets setpoints through while the person in control has started **Follow** and keeps that page open; any flight key, Pause, the RC mode switch or a lost tracker ends follow and the drone holds. The ground station caps every setpoint at the drone's speed limit and PX4's own.

**Track IDs** survive occlusions and people leaving and re-entering the picture: `id_memory.py` keeps each confirmed track's colour appearance (learnt only while it overlaps nobody) and heading, and a newly confirmed track first gets the ID of a person lost in the last `id_memory_s` seconds if appearance, size and position (where they were heading, or the same picture edge) agree, and the match is clearly better than any other. ByteTrack's own revival of a lost track by box overlap must also pass the colour check after 0.5 s, so someone else stepping into the spot doesn't take the ID. Settings (perception node, `tracking.yaml`): `id_memory_s` (10 s, 0 = off), `id_appearance_max` (0.30), `id_gate_base` / `id_gate_growth` (0.10 + 0.10 per second, of the picture diagonal), `id_min_margin` (0.05). Tests: `src/tracker_perception/test/test_id_memory.py` (occlusion, re-entry, turning back while hidden, crossing, a different person, look-alikes, a crowd).

## Limitations

* The feet-ray range assumes flat ground.
* No obstacle avoidance; the follow altitude must clear the surroundings.
* Re-identification uses colour, so people dressed alike are not told apart after a long occlusion (the ID memory then gives a new ID rather than guess); a learned embedding would slot into `appearance.py`.
* The video delay used for timestamps is a calibrated setting, not measured per frame; a capture-time stamp from the camera would remove that assumption.
