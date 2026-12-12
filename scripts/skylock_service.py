#!/usr/bin/env python3
"""SkyLock's service on the platform server: starts SkyLock when someone switches Detect on.

Runs all the time (systemd: scripts/skylock.service). It connects to the platform's API on this
computer and waits. When a user switches Detect on for a drone, the platform sends which drone and
which camera, and what that camera is: its field of view, tilt and delay (simulation or real drone is
part of that, nothing is configured here). The service then:

  1. measures the camera's picture size from the stream itself (ffprobe),
  2. writes those settings to a parameter file, loaded after tracking.yaml / real.yaml / platform.yaml,
  3. starts  ros2 launch tracker_bringup platform.launch.py  for that drone and camera.

Another camera or another drone: SkyLock is restarted with the new settings (the tracker reads its camera
settings once at start). Detect off for a few minutes: the platform says stop. One drone at a time.

    VISION_SECRET   read from /opt/drone-platform/infra/.env (PLATFORM_ENV), or the environment
    PLATFORM_API    http://127.0.0.1:8000
    SKYLOCK_ARGS    extra launch arguments, e.g. "imgsz:=640 weights:=/path/yolo11s.pt"

Test it by hand:  scripts/skylock_service.py   (Ctrl+C stops it and SkyLock)
"""
import asyncio
import json
import math
import os
import shlex
import signal
import socket
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

import websockets

WS = Path(__file__).resolve().parent.parent
VERSION = "2026.12.12"
PROBE_TIMEOUT_S = 12          # one ffprobe attempt
PROBE_FOR_S = 75              # keep trying this long (the ground station may still be starting the camera)
STOP_GRACE_S = 8
SIM_CAMERA_OFFSET = [0.12, 0.03, 0.24]     # where PX4's mono_cam sits on gz_x500_mono_cam (model.sdf)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def read_secret():
    s = os.environ.get("VISION_SECRET", "")
    env = Path(os.environ.get("PLATFORM_ENV", "/opt/drone-platform/infra/.env"))
    if not s and env.is_file():
        for line in env.read_text().splitlines():
            if line.startswith("VISION_SECRET="):
                s = line.split("=", 1)[1].strip().strip('"').strip("'")
    return s


def device_name():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                             text=True, timeout=5).stdout.strip().splitlines()
        return out[0] if out else "CPU"
    except (OSError, subprocess.SubprocessError):
        return "CPU"


def model_name():
    for a in shlex.split(os.environ.get("SKYLOCK_ARGS", "")):
        if a.startswith("weights:="):
            return Path(a.split(":=", 1)[1]).stem
    return "yolo11l"                                 # platform.launch.py's default


def probe(url):
    """(width, height) of the stream, or raises RuntimeError with ffprobe's complaint."""
    cmd = ["ffprobe", "-v", "error", "-rtsp_transport", "tcp", "-select_streams", "v:0",
           "-show_entries", "stream=width,height", "-of", "json", url]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=PROBE_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        raise RuntimeError("no picture from the camera (timed out)")
    try:
        st = json.loads(r.stdout or "{}")["streams"][0]
        return int(st["width"]), int(st["height"])
    except (KeyError, IndexError, ValueError):
        err = (r.stderr or "").strip().splitlines()
        raise RuntimeError(err[-1].replace(url, "<camera>") if err else "no picture from the camera")


def params_yaml(job, w, h):
    """Settings for this camera and drone, loaded last (they win over real.yaml)."""
    hfov = float(job["hfov_deg"])
    pitch_down = -float(job.get("tilt_deg") or 0.0)            # website: negative = down; SkyLock: positive
    follow = {"camera_hfov": round(math.radians(hfov), 4), "camera_pitch_deg": pitch_down,
              "v_max_xy": float(job["follow_max"])}
    if job.get("sim"):
        follow["camera_offset"] = SIM_CAMERA_OFFSET
    doc = {"rtsp_camera": {"ros__parameters": {"width": w, "height": h, "hfov_deg": hfov,
                                               "latency": round(float(job["delay_s"]), 3)}},
           "follow": {"ros__parameters": follow},
           "platform_link": {"ros__parameters": {"camera_id": job["camera_id"]}}}
    lines = [f"# Written by skylock_service.py for {job.get('aircraft_name')} / {job.get('camera_name')} "
             f"({job.get('camera_label')}{', simulation' if job.get('sim') else ''}). Overwritten each start."]
    for node, body in doc.items():
        lines += [f"{node}:", "  ros__parameters:"]
        for k, v in body["ros__parameters"].items():
            lines.append(f"    {k}: {json.dumps(v)}")
    return "\n".join(lines) + "\n"


class Runner:
    def __init__(self, send):
        self.send = send
        self.proc = None
        self.job = None
        self.task = None
        self.tail = deque(maxlen=30)
        self.params_path = WS / "log" / "platform_job.yaml"

    async def status(self, state, error=None):
        await self.send({"type": "status", "state": state, "error": error,
                         "aircraft_id": (self.job or {}).get("aircraft_id")})

    async def start(self, job):
        await self.stop(quiet=True)
        self.job = job
        self.task = asyncio.create_task(self._run(job))

    async def _run(self, job):
        await self.status("starting")
        t0, last = time.monotonic(), None
        while True:
            try:
                w, h = await asyncio.to_thread(probe, job["camera_url"])
                break
            except RuntimeError as e:
                last = str(e)
                if time.monotonic() - t0 > PROBE_FOR_S:
                    log("camera not readable:", last)
                    await self.status("failed", f"The camera isn't streaming to the server ({last}). "
                                                "Check it plays in the live view.")
                    return
                await asyncio.sleep(3)
        self.params_path.parent.mkdir(parents=True, exist_ok=True)
        self.params_path.write_text(params_yaml(job, w, h))
        log(f"start: {job.get('aircraft_name')} / {job.get('camera_name')} {w}x{h} {job['hfov_deg']:.1f} deg "
            f"tilt {job.get('tilt_deg', 0)} delay {job['delay_s']:.2f} s follow <= {job['follow_max']} m/s"
            f"{' (simulation)' if job.get('sim') else ''}")
        ros = next((p for p in ("/opt/ros/jazzy/setup.bash", "/opt/ros/humble/setup.bash") if Path(p).exists()), None)
        if ros is None:
            return await self.status("failed", "ROS 2 is not installed on the server.")
        api = os.environ.get("PLATFORM_API", "http://127.0.0.1:8000").rstrip("/")
        launch = ["ros2", "launch", "tracker_bringup", "platform.launch.py", f"aircraft:={job['aircraft_id']}",
                  f"camera_url:={job['camera_url']}", f"params:={self.params_path}",
                  f"platform_url:={api.replace('http', 'ws', 1)}/api/internal/vision/",
                  *shlex.split(os.environ.get("SKYLOCK_ARGS", ""))]
        cmd = f"source {ros} && source {WS}/install/setup.bash && exec " + " ".join(shlex.quote(a) for a in launch)
        env = {**os.environ, "TRACKING_WS": str(WS), "VISION_SECRET": os.environ["VISION_SECRET"],
               "PYTHONUNBUFFERED": "1"}
        self.proc = await asyncio.create_subprocess_exec(
            "bash", "-c", cmd, env=env, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
            start_new_session=True)
        await self.status("running")                 # the platform shows it running once SkyLock connects
        async for raw in self.proc.stdout:
            line = raw.decode("utf-8", "replace").rstrip().replace(job["camera_url"], "<camera>")
            self.tail.append(line)
            print(line, flush=True)
        code = await self.proc.wait()
        self.proc = None
        if self.job is job:                           # not stopped by us: it ended by itself
            errs = [l for l in self.tail if "ERROR" in l or "Error" in l or "Traceback" in l] or list(self.tail)[-3:]
            log(f"SkyLock exited ({code})")
            await self.status("failed", f"SkyLock stopped by itself (exit {code}): " + " | ".join(errs[-2:])[:250])
            self.job = None

    async def stop(self, quiet=False):
        job, self.job = self.job, None
        p = self.proc
        if self.task and not self.task.done() and p is None:
            self.task.cancel()                        # still probing the camera
        if p is not None and p.returncode is None:
            log("stopping SkyLock")
            for sig, wait in ((signal.SIGINT, STOP_GRACE_S), (signal.SIGTERM, 4), (signal.SIGKILL, 2)):
                try:
                    os.killpg(p.pid, sig)
                except ProcessLookupError:
                    break
                try:
                    await asyncio.wait_for(p.wait(), wait)
                    break
                except asyncio.TimeoutError:
                    continue
        self.proc = None
        if job is not None and not quiet:
            await self.status("idle")


async def main():
    secret = read_secret()
    if not secret:
        sys.exit("VISION_SECRET is not set (infra/.env on the platform server, see DEPLOY.md 9c)")
    os.environ["VISION_SECRET"] = secret
    api = os.environ.get("PLATFORM_API", "http://127.0.0.1:8000").rstrip("/")
    url = api.replace("http", "ws", 1) + f"/api/internal/vision/{secret}/supervisor"
    out = asyncio.Queue()
    runner = Runner(out.put)
    backoff = 1.0
    stop_ev = asyncio.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        asyncio.get_running_loop().add_signal_handler(sig, stop_ev.set)
    while not stop_ev.is_set():
        try:
            async with websockets.connect(url, open_timeout=10, ping_interval=20) as ws:
                log("connected to the platform")
                backoff = 1.0
                await ws.send(json.dumps({"type": "hello", "host": socket.gethostname(), "model": model_name(),
                                          "device": device_name(), "version": VERSION}))
                if runner.job:                                     # still running from before a reconnect
                    await runner.status("running")

                async def pump():
                    while True:
                        await ws.send(json.dumps(await out.get()))
                sender = asyncio.create_task(pump())
                stopper = asyncio.create_task(stop_ev.wait())
                try:
                    while True:
                        recv = asyncio.create_task(ws.recv())
                        done, _ = await asyncio.wait({recv, stopper, sender}, return_when=asyncio.FIRST_COMPLETED)
                        if recv not in done:
                            recv.cancel()
                            if sender in done:
                                sender.result()
                            break
                        m = json.loads(recv.result())
                        if m.get("type") == "start":
                            await runner.start(m)
                        elif m.get("type") == "stop":
                            await runner.stop()
                finally:
                    sender.cancel()
                    stopper.cancel()
        except (OSError, websockets.WebSocketException, asyncio.TimeoutError) as e:
            log(f"platform not reachable ({e!r}); retrying in {backoff:.0f} s")
        if stop_ev.is_set():
            break
        try:
            await asyncio.wait_for(stop_ev.wait(), backoff)
        except asyncio.TimeoutError:
            pass
        backoff = min(30.0, backoff * 2)
    await runner.stop(quiet=True)


if __name__ == "__main__":
    asyncio.run(main())
