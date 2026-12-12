"""Real drone through the Intelis Fleet Management System: the website is the operator console.

  VISION_SECRET=... ros2 launch tracker_bringup platform.launch.py aircraft:=<id> camera_url:=<rtsp> [passive:=true]

Same perception and follow controller as real.launch.py (same parameters, tracking.yaml + real.yaml);
platform_link replaces bridge_link and the operator console: the drone is reached through the platform's
server, and locking / following is done on the website by whoever is in control.
"""
import os
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def launch_setup(context):
    bringup = Path(get_package_share_directory('tracker_bringup'))
    ws = Path(os.environ.get('TRACKING_WS') or bringup.parents[3])
    params = [str(bringup / 'config' / 'tracking.yaml'), str(bringup / 'config' / 'real.yaml'),
              str(bringup / 'config' / 'platform.yaml')]
    extra = LaunchConfiguration('params').perform(context)
    if extra:                                             # e.g. sim_gz.yaml for the PX4 SITL camera
        path = Path(extra) if '/' in extra else bringup / 'config' / extra
        if not path.is_file():
            raise RuntimeError(f'params file not found: {path}')
        params.append(str(path))
    weights = LaunchConfiguration('weights').perform(context) or str(ws / 'assets' / 'weights' / 'yolo11l.pt')
    venv = ws / '.venv' / 'bin' / 'python'
    prefix = [str(venv)] if venv.exists() else None      # torch / ultralytics live in the venv
    extra_perception = {}
    imgsz = LaunchConfiguration('imgsz').perform(context)
    if imgsz:
        extra_perception['imgsz'] = int(imgsz)

    cam_prm = {'url': LaunchConfiguration('camera_url').perform(context)}
    latency = LaunchConfiguration('camera_latency').perform(context)
    if latency:
        cam_prm['latency'] = float(latency)              # default: real.yaml (the video link's delay)
    camera = Node(package='tracker_hw', executable='rtsp_camera', name='rtsp_camera', output='screen',
                  parameters=params + [cam_prm])
    passive = LaunchConfiguration('passive').perform(context).lower() in ('1', 'true', 'yes')
    link_prm = {'passive': passive, 'aircraft_id': LaunchConfiguration('aircraft').perform(context)}
    url = LaunchConfiguration('platform_url').perform(context)
    if url:
        link_prm['url'] = url
    link = Node(package='tracker_hw', executable='platform_link', name='platform_link', output='screen',
                parameters=params + [link_prm])
    perception = Node(package='tracker_perception', executable='perception_node', name='perception',
                      prefix=prefix, output='screen', parameters=params + [{'weights': weights, **extra_perception}])
    follow = Node(package='tracker_control', executable='follow_node', name='follow', output='screen',
                  parameters=params + [{'record_dir': str(ws / 'log' / 'flights')}])   # flight recorder CSV
    return [camera, link, perception, follow]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('aircraft', description='the aircraft id on the platform (Fleet page)'),
        DeclareLaunchArgument('camera_url', description='RTSP address of that camera (run_platform.sh asks the server)'),
        DeclareLaunchArgument('weights', default_value='', description='YOLO weights path'),
        DeclareLaunchArgument('params', default_value='',
                              description='extra settings file, last (e.g. sim_gz.yaml for the PX4 SITL camera)'),
        DeclareLaunchArgument('platform_url', default_value='',
                              description='the platform server (default: platform.yaml, ws://127.0.0.1:8000/...)'),
        DeclareLaunchArgument('camera_latency', default_value='',
                              description='video delay in seconds (default: real.yaml, 0.25; 0 for a video file)'),
        DeclareLaunchArgument('imgsz', default_value='', description='detector input size (default: real.yaml)'),
        DeclareLaunchArgument('passive', default_value='false',
                              description='observe only: track and show on the website, never command the drone'),
        OpaqueFunction(function=launch_setup),
    ])
