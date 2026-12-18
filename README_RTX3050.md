# RTX 3050 live camera preview
Use the existing Python 3.10 / torch 2.6.0+cu126 / transformers 4.57.1 environment.

```bash
source .venv/bin/activate
python florence2_pillars_camera.py --camera 0 --device cuda --dtype float16 --interval 0.1
```
Live camera and latest annotated inference frame appear in separate windows. Q or Esc exits. No image or JSON files are saved. --interval sets minimum time between inference starts. --count 0 runs continuously. ROS mode retains request-driven publishing and requires compatible rclpy. The displayed estimate requires calibrated focal length and pillar spacing. GUI desktop and GUI-enabled OpenCV required.
