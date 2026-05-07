# LeRobot Multi-Model Jetson Starter

This repo is local-use only and assumes this image already exists locally:
- `icas/lerobot_dev_data:0.5.0`

Models covered:
- `smolvla`
- `pi05` (pi0.5)

## Prerequisites

- Jetson + NVIDIA Container Runtime
- Docker
- Cameras at `/dev/video*`
- Arms at `/dev/ttyACM*`

Expected ports:
- follower arm: `/dev/ttyACM0`
- leader arm: `/dev/ttyACM1`

Allow local Docker containers to access X11 (prevents `pynput` DISPLAY errors):

```bash
xhost +local:root
```

## Option A: Temporary session (auto-removes on exit)

### smolvla

```bash
docker run --rm -it --name tmp_lr_smolvla --runtime nvidia --network host --privileged \
  -e DISPLAY=$DISPLAY \
  -v /tmp/.X11-unix:/tmp/.X11-unix \
  -v /dev:/dev \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
  -v "$HOME/Robotics/lerobot_data:/data" \
  -v "$HOME/Robotics:/workspace" \
  icas/lerobot_dev_data:0.5.0 bash
```

### pi05

```bash
docker run --rm -it --name tmp_lr_pi05 --runtime nvidia --network host --privileged \
  -e DISPLAY=$DISPLAY \
  -v /tmp/.X11-unix:/tmp/.X11-unix \
  -v /dev:/dev \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
  -v "$HOME/Robotics/lerobot_data:/data" \
  -v "$HOME/Robotics:/workspace" \
  icas/lerobot_dev_data:0.5.0 bash
```

## Option B: Persistent per-model containers

### Create container (one-time)

### smolvla

```bash
docker create -it \
  --name icas_lr_smolvla \
  --runtime nvidia \
  --network host \
  --privileged \
  -e DISPLAY=$DISPLAY \
  -v /tmp/.X11-unix:/tmp/.X11-unix \
  -v /dev:/dev \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
  -v "$HOME/Robotics/lerobot_data:/data" \
  -v "$HOME/Robotics:/workspace" \
  icas/lerobot_dev_data:0.5.0 \
  bash -lc "sleep infinity"
```

### pi05

```bash
docker create -it \
  --name icas_lr_pi05 \
  --runtime nvidia \
  --network host \
  --privileged \
  -e DISPLAY=$DISPLAY \
  -v /tmp/.X11-unix:/tmp/.X11-unix \
  -v /dev:/dev \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
  -v "$HOME/Robotics/lerobot_data:/data" \
  -v "$HOME/Robotics:/workspace" \
  icas/lerobot_dev_data:0.5.0 \
  bash -lc "sleep infinity"
```

### Start + enter session

```bash
docker start icas_lr_smolvla icas_lr_pi05
```

```bash
docker exec -it icas_lr_smolvla bash
# or: icas_lr_pi05
```

### Install deps (one-time per model)

```bash
docker exec icas_lr_smolvla bash -lc "
  unset PIP_INDEX_URL PIP_EXTRA_INDEX_URL
  export PIP_INDEX_URL='https://pypi.org/simple'
  python3 -m pip install -c /workspace/lerobot_multi_model_repo/constraints-jetson.txt -r /workspace/lerobot_multi_model_repo/requirements/smolvla.txt
"

docker exec icas_lr_pi05 bash -lc "
  unset PIP_INDEX_URL PIP_EXTRA_INDEX_URL
  export PIP_INDEX_URL='https://pypi.org/simple'
  python3 -m pip install -c /workspace/lerobot_multi_model_repo/constraints-jetson.txt -r /workspace/lerobot_multi_model_repo/requirements/pi05.txt
"
```

## Camera-only inference (no actuation)

```bash
docker exec -it icas_lr_smolvla /opt/venv/bin/python3 /workspace/lerobot_multi_model_repo/bin/model_camera_inference.py --model smolvla
docker exec -it icas_lr_pi05    /opt/venv/bin/python3 /workspace/lerobot_multi_model_repo/bin/model_camera_inference.py --model pi05
```

## Calibrate

```bash
lerobot-calibrate \
  --robot.type=so101_follower \
  --robot.port=/dev/ttyACM0 \
  --robot.id=hashem_follower_arm

lerobot-calibrate \
  --teleop.type=so101_leader \
  --teleop.port=/dev/ttyACM1 \
  --teleop.id=hashem_leader_arm
```

If needed first:

```bash
lerobot-setup-motors \
  --robot.type=so101_follower \
  --robot.port=/dev/ttyACM0

lerobot-setup-motors \
  --teleop.type=so101_leader \
  --teleop.port=/dev/ttyACM1
```

## Teleoperate

```bash
lerobot-teleoperate \
  --robot.type=so101_follower \
  --robot.port=/dev/ttyACM0 \
  --robot.id=hashem_follower_arm \
  --robot.cameras="{ camera1: {type: opencv, index_or_path: '/dev/video2', width: 640, height: 480, fps: 15, warmup_s: 3, fourcc: 'YUYV'}, camera2: {type: opencv, index_or_path: '/dev/video0', width: 640, height: 480, fps: 15, warmup_s: 3, fourcc: 'UYVY'} }" \
  --teleop.type=so101_leader \
  --teleop.port=/dev/ttyACM1 \
  --teleop.id=hashem_leader_arm
```

## Record data (no policy)

```bash
TS=$(date +%Y%m%d_%H%M%S)
lerobot-record \
  --robot.type=so101_follower \
  --robot.port=/dev/ttyACM0 \
  --robot.id=hashem_follower_arm \
  --robot.cameras="{ camera1: {type: opencv, index_or_path: '/dev/video2', width: 640, height: 480, fps: 15, warmup_s: 3, fourcc: 'YUYV'}, camera2: {type: opencv, index_or_path: '/dev/video0', width: 640, height: 480, fps: 15, warmup_s: 3, fourcc: 'UYVY'} }" \
  --teleop.type=so101_leader \
  --teleop.port=/dev/ttyACM1 \
  --teleop.id=hashem_leader_arm \
  --dataset.single_task="Pick and place into cup." \
  --dataset.repo_id=ArshiaE/so101_pick_and_place_${TS} \
  --dataset.episode_time_s=20 \
  --dataset.num_episodes=3 \
  --dataset.push_to_hub=false
```

## Camera + actual actuation per model

### smolvla

```bash
TS=$(date +%Y%m%d_%H%M%S)
lerobot-record \
  --robot.type=so101_follower \
  --robot.port=/dev/ttyACM0 \
  --robot.id=hashem_follower_arm \
  --robot.cameras="{ camera1: {type: opencv, index_or_path: '/dev/video2', width: 640, height: 480, fps: 10, warmup_s: 3, fourcc: 'YUYV'}, camera2: {type: opencv, index_or_path: '/dev/video0', width: 640, height: 480, fps: 10, warmup_s: 3, fourcc: 'UYVY'} }" \
  --teleop.type=so101_leader \
  --teleop.port=/dev/ttyACM1 \
  --teleop.id=hashem_leader_arm \
  --dataset.single_task="Pick and place into cup." \
  --dataset.repo_id=ArshiaE/eval_smolvla_${TS} \
  --dataset.episode_time_s=20 \
  --dataset.num_episodes=3 \
  --dataset.push_to_hub=false \
  --dataset.streaming_encoding=true \
  --dataset.encoder_threads=2 \
  --policy.path=ArshiaE/smolvla_all_tasks_100_percent_merged-pick-and-place-into-cup \
  --policy.device=cuda \
  --play_sounds=false
```

### pi05

```bash
TS=$(date +%Y%m%d_%H%M%S)
lerobot-record \
  --robot.type=so101_follower \
  --robot.port=/dev/ttyACM0 \
  --robot.id=hashem_follower_arm \
  --robot.cameras="{ side: {type: opencv, index_or_path: '/dev/video2', width: 640, height: 480, fps: 10, warmup_s: 3, fourcc: 'YUYV'}, top: {type: opencv, index_or_path: '/dev/video0', width: 640, height: 480, fps: 10, warmup_s: 3, fourcc: 'UYVY'} }" \
  --teleop.type=so101_leader \
  --teleop.port=/dev/ttyACM1 \
  --teleop.id=hashem_leader_arm \
  --dataset.single_task="Pick and place into cup." \
  --dataset.repo_id=ArshiaE/eval_pi05_${TS} \
  --dataset.episode_time_s=20 \
  --dataset.num_episodes=3 \
  --dataset.push_to_hub=false \
  --dataset.streaming_encoding=true \
  --dataset.encoder_threads=2 \
  --policy.path=ArshiaE/pi05_pick_and_place \
  --policy.device=cuda \
  --play_sounds=false
```

## Stop persistent containers

```bash
docker stop icas_lr_smolvla icas_lr_pi05
```
