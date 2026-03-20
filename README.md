# LanderPI: Autonomous Search-and-Rescue

[![python](https://img.shields.io/badge/python-3.10%2B-3776AB.svg?style=flat-square)](./setup.py)
[![ros2](https://img.shields.io/badge/ROS%202-Humble-22314E.svg?style=flat-square)](./README.md)
[![platform](https://img.shields.io/badge/platform-LanderPI-6f42c1.svg?style=flat-square)](./README.md)

## Disclaimer

This repo is no longer maintained or supported.

It was put together as an intensive two-week project for the **25WSP909 Robotics Control and Automation** module at **Loughborough University**, as part of the **WSPT01 MSc Advanced Manufacturing Engineering and Management** programme.

Since it was built in a pretty short space of time, it has several **known bugs**, rough edges, and bits that would need cleaning up or reworking before it could be considered stable or production-ready.

I’ve kept it public mainly for reference and portfolio purposes. There’s also a full write-up of the project on my [portfolio website](https://jshade.co.uk/landerpi-autonomous-search-and-rescue/).

**Use it at your own discretion.**

---

## Overview

**LanderPI: Autonomous Search-and-Rescue** is a ROS 2 software project developed for the **Hiwonder LanderPI** platform.

The aim of the system is to run an end-to-end autonomous search-and-rescue style scenario by combining:

- vision-based line following
- green beacon tracking
- reactive LiDAR obstacle avoidance
- gesture-based human-robot interaction
- mission orchestration through a finite-state controller

The software was designed as a modular ROS 2 stack so individual behaviours could be tested and tuned quickly during limited on-robot lab time.

For the full background and project write-up, see the [portfolio write-up](https://jshade.co.uk/landerpi-autonomous-search-and-rescue/).

---

## Mission flow

The scenario is split into a few main stages:

1. **Line following**  
   The robot follows a marked route using camera-based line tracking.

2. **Green beacon navigation**  
   Once the route phase finishes, the robot transitions into beacon tracking. A green cylindrical marker is used as a beacon analogue, detected through HSV colour segmentation and centroid tracking.

3. **Obstacle avoidance**  
   While tracking the beacon, the robot monitors LiDAR data. If an obstacle enters the safety threshold, navigation is gated and the robot performs a reactive avoidance manoeuvre by scanning and selecting the freer side.

4. **Human-robot interaction**  
   The final stage uses gesture recognition to trigger response behaviours and audio feedback.

5. **Scenario control**  
   A finite-state controller handles transitions, arbitration between behaviours, and basic fail-safe handling.

---

## Key features

- **Modular ROS 2 architecture** for quick testing and easier behaviour-level debugging
- **Vision-based navigation** for both route following and beacon acquisition
- **PID-based visual servoing** to steer toward the tracked green target
- **Reactive LiDAR obstacle avoidance** with scan-and-select logic
- **Gesture-based HRI** with debounce handling and response actions
- **Parameter-driven tuning** for faster on-robot adjustment
- **Lightweight implementation** aimed at working within platform compute limits

---

## Repository structure

This repository contains the software for **LanderPI: Autonomous Search-and-Rescue**, built to run on the **Hiwonder LanderPI** platform.

### Main files

- `line_following.py`  
  Line-following behaviour for the route phase.

- `green_nav.py`  
  Green beacon tracking and motion control, including obstacle-aware navigation.

- `lidar_controller.py`  
  LiDAR-related support logic used by the navigation stack.

- `HRI.py`  
  Gesture-based human-robot interaction behaviour.

- `scenario_pkg/`  
  Scenario orchestration package that coordinates the mission stages and behaviour transitions.

- `green_nav.launch.py` / `green_nav_with_sensors.launch.py`  
  Launch files for running the beacon navigation stack.

- `setup.py`  
  Python package setup for the repo.

---

## Notes

This repository reflects the state of the project as it was submitted and demonstrated.

It is **not** packaged as a polished robotics framework, and parts of it are tightly tied to the original coursework setup, ROS 2 workspace layout, and test environment. The most useful parts of the repo are the behaviour modules, the scenario orchestration approach, and the practical ROS 2 command flow.

---

## Outcome

In lab trials, the system demonstrated the intended autonomy chain:

- route completion
- beacon acquisition
- obstacle negotiation
- gesture response

The project received a **first-class grade**.

---

## Useful commands

## Line following program

Launch with debug enabled:

```bash
ros2 launch app line_following_node.launch.py debug:=true
```

Enter the line-following routine:

```bash
ros2 service call /line_following/enter std_srvs/srv/Trigger {}
```

Allow the node to drive:

```bash
ros2 service call /line_following/set_running std_srvs/srv/SetBool "{data: True}"
```

## Green nav program

Launch required topics:

```bash
ros2 launch green_nav_pkg green_nav_with_sensors.launch.py
```

Launch `green_nav` with debug features:

```bash
ros2 run green_nav_pkg green_nav --ros-args -p debug:=true
```

Start the program:

```bash
ros2 service call /green_nav/enter std_srvs/srv/Trigger {}
```

Rebuild the package:

```bash
cd ~/ros2_ws
colcon build --packages-select green_nav_pkg --symlink-install
```

Replace the program file with a new build:

```bash
cp /home/ubuntu/shared/green_nav.py ~/ros2_ws/src/green_nav_pkg/green_nav_pkg/
```

## HRI program

Launch the gesture-based controller:

```bash
ros2 launch HRI_pkg HRI_control.launch.py
```

## Scenario manager (`scenario_pkg`)

Build and source:

```bash
cp -r /home/ubuntu/shared/scenario_pkg ~/ros2_ws/src/
cd ~/ros2_ws
rm -rf build/scenario_pkg install/scenario_pkg log/latest
colcon build --packages-select scenario_pkg --symlink-install
source /opt/ros/humble/setup.bash
source ~/ros2_ws/install/setup.bash
```

Create launcher stub:

```bash
mkdir -p ~/ros2_ws/install/scenario_pkg/lib/scenario_pkg
cat > ~/ros2_ws/install/scenario_pkg/lib/scenario_pkg/scenario_runner <<'EOF'
#!/usr/bin/env bash
exec /usr/bin/env python3 -m scenario_pkg.scenario_runner "$@"
EOF
chmod +x ~/ros2_ws/install/scenario_pkg/lib/scenario_pkg/scenario_runner
```

Launch the orchestrated mission (line following -> green nav -> HRI):

```bash
ros2 launch scenario_pkg scenario.launch.py
```

Run the node directly:

```bash
ros2 run scenario_pkg scenario_runner
```

Copy audio prompts into the scenario manager `feedback_voice` directory:

```bash
cp /home/ubuntu/shared/warning.wav ~/ros2_ws/src/scenario_pkg/scenario_pkg/feedback_voice/
cp /home/ubuntu/shared/start_track_green.wav ~/ros2_ws/src/scenario_pkg/scenario_pkg/feedback_voice/
cp /home/ubuntu/shared/find_target.wav ~/ros2_ws/src/scenario_pkg/scenario_pkg/feedback_voice/
cp /home/ubuntu/shared/Danger.wav ~/ros2_ws/src/scenario_pkg/scenario_pkg/feedback_voice/
cp /home/ubuntu/shared/Survivor.wav ~/ros2_ws/src/scenario_pkg/scenario_pkg/feedback_voice/
```

Useful run-time knobs:

```bash
# Adjust camera tuning used for transitions (default DEPTH_CAMERA_TYPE=aurora)
DEPTH_CAMERA_TYPE=usb_cam ros2 launch scenario_pkg scenario.launch.py

# Quiet or boost voice prompts (default VOICE_VOLUME=90)
VOICE_VOLUME=70 ros2 run scenario_pkg scenario_runner

# Confirm node is alive and reading images
ros2 topic echo /camera/image_raw --no-arr

# Enable verbose debugging and pipe child stdout/stderr into runner logs
ros2 run scenario_pkg scenario_runner --ros-args -p debug_mode:=true

# Save transition snapshots to /tmp/scenario_debug
ros2 run scenario_pkg scenario_runner --ros-args -p save_debug_images:=true

# Query live status
ros2 service call /get_status std_srvs/srv/Trigger {}

# Override stage (LINE/GREEN/HRI/NEXT)
ros2 service call /set_stage interfaces/srv/SetString "{data: 'GREEN'}"
```

---

## Portfolio

A fuller summary of the project, design decisions, and results is available here:

- [LanderPI: Autonomous Search-and-Rescue project write-up](https://jshade.co.uk/landerpi-autonomous-search-and-rescue/)
