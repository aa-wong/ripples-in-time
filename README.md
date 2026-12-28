# Ripples in Time — Perception Layer

![Ripples in Time at Trillium Park, Ontario Place](https://awe-portfolio-assets.s3.us-east-1.amazonaws.com/ripples-in-time/20260228-dscf0472.jpg)

**Ripples in Time** is a human-scale spatial clock that renders the passing of time and movement through space as light and colour. A ring of pillars pulses gently to mark hours and minutes, while visitor movement becomes part of the interactive composition — the landscape and its inhabitants dancing together through changes in light.

The installation was presented as part of [*Lumière: The Art of Light*](https://www.ontarioplace.com/) at Trillium Park, Ontario Place (January–March 2026), under the theme *"Rhythms of Light: Motion, Sound, and Time"* — one of 14 light installations by Ontario-based artists, on view nightly from 6pm to 11pm.

This repository contains the **computer vision perception layer** of the installation: real-time people detection and proximity sensing that ran on NVIDIA Jetson Nano units at each pillar, feeding presence and movement data into the lighting composition system.

## How It Works

The perception system uses [YOLOv8](https://github.com/ultralytics/ultralytics) (nano variant, optimized for edge inference) to watch the space around each pillar:

- **People detection** (`people_detector.py`) — detects and counts visitors in frame, providing presence data for the time-driven lighting compositions.
- **Proximity detection** (`proximity_detector.py`) — measures how close visitors get to a reference object (the pillar), triggering interaction events when someone enters the threshold zone. The reference can be auto-detected from COCO classes or manually defined as a region of interest (ROI).
- **Pillar-ring pipeline** (`ripples_in_time_*.ipynb` + `run_detection.py`) — one distant, angled camera watches the whole ring. Each visitor's position is corrected for the camera angle and checked against every pillar, and the triggers are sent to TouchDesigner over OSC.

Both run in real time on a Jetson Nano, with optional TensorRT export for faster on-device inference.

## Repository Contents

| File | Description |
| --- | --- |
| `people_detector.py` | Standalone people detection + counting CLI (webcam or video file) |
| `proximity_detector.py` | Person-to-pillar proximity detection CLI with ROI selection, alerts, and visualization |
| `people_detection_notebook.ipynb` | Interactive notebook for testing people detection with live camera preview |
| `proximity_detection_notebook.ipynb` | Interactive notebook for tuning proximity detection: ROI selection, thresholds, Jetson performance tips |
| `ripples_in_time_imx585.ipynb` | Pillar-ring setup for the Arducam IMX585 4K camera: calibration, detection tests, and saving the config for background detection |
| `ripples_in_time_webcam.ipynb` | The same pillar-ring setup for a Logitech USB webcam at 1080p |
| `camera_positioning.ipynb` | Re-aim either camera without recalibrating, using the saved settings |
| `run_detection.py` | Background pillar-ring detection for the installation, configured from the notebooks; starts at boot and restarts after a crash |

## Setup

### Conda environment (recommended)

```bash
# Create and activate the environment
conda create -n ripples-in-time python=3.10 -y
conda activate ripples-in-time

# Install dependencies
pip install ultralytics opencv-python numpy

# For the notebooks
pip install jupyter ipywidgets
```

Or create the environment from the included `environment.yml`:

```bash
conda env create -f environment.yml
conda activate ripples-in-time
```

The YOLOv8 nano weights (`yolov8n.pt`) download automatically on first run.

### Plain pip

```bash
pip install ultralytics opencv-python numpy
```

### Jetson Nano

```bash
sudo apt-get update
sudo apt-get install python3-pip libopenblas-base libopenmpi-dev
pip3 install numpy opencv-python ultralytics
```

For the pillar-ring notebooks, skip these pip commands and let Cell 1 install what's missing. On Jetson images that come with a CUDA/GStreamer build of OpenCV (such as the Qengineering Ubuntu 20.04 image), `pip install opencv-python` replaces it with a CPU-only build. Cell 1 also pins `ultralytics==8.0.239`, because later versions need `polars`, which has no Jetson Nano build.

For best performance on Jetson, run with `--tensorrt` — the first run exports the model to a TensorRT engine (takes a few minutes), and subsequent runs load it directly.

## Usage

### People detection

```bash
python people_detector.py                     # webcam
python people_detector.py --source video.mp4  # video file
python people_detector.py --tensorrt          # TensorRT (Jetson)
python people_detector.py --output out.mp4    # record annotated output
```

### Proximity detection

```bash
# Manually select the pillar region from the first frame
python proximity_detector.py --select-roi

# Or auto-detect a reference object by COCO class
python proximity_detector.py --reference-class "fire hydrant"

# Tune the trigger distance (pixels) and confidence
python proximity_detector.py --select-roi --threshold 200 --confidence 0.6
```

Runtime keys: `q` quit · `r` reselect ROI · `s` save screenshot.

### Notebooks

The notebooks provide a live-preview workflow for on-site setup: preview the camera feed with a coordinate grid, pick ROI coordinates, tune thresholds, and record test footage — all without leaving Jupyter.

```bash
jupyter notebook proximity_detection_notebook.ipynb
```

### Pillar-ring pipeline

`ripples_in_time_imx585.ipynb` (Arducam IMX585) and `ripples_in_time_webcam.ipynb` (Logitech USB webcam) each watch the whole ring from one distant, angled camera and send pillar triggers to TouchDesigner over OSC. They are written for a Jetson Nano running Python 3.8 with a CUDA/GStreamer build of OpenCV and a Jetson build of PyTorch already installed. The first cell installs any other missing libraries.

1. Plug in the camera. The Arducam needs a USB 3.0 port.
2. In Cell 2, set `RING_DIAMETER_CM` (center to center across the ring), `NUM_PILLARS`, and the TouchDesigner IP and port.
3. Run Cells 0, 1, 2, 2b and 2c. Cell 0 pauses background detection, if it is running, to free the camera. Cell 2c lists the camera's formats and controls, and can lock exposure and white balance (and focus on the webcam).
4. Use Cell 2d to aim the camera, and set `DIGITAL_ZOOM` in Cell 2b.
5. In Cell 4, click the pillar bases in order around the ring, starting with pillar 1. Recalibrate after any change to the zoom or view. If the camera only got bumped, re-aim it with `camera_positioning.ipynb` instead (see below).
6. Run Cells 6 and 7, check detections with Cell 9, and try the live loop in Cell 8.
7. Run Cell 11 to save the configuration and start background detection for the installation (see below).

Ground distances are corrected for the camera angle, assuming flat ground and evenly spaced pillars.

#### Running unattended

The notebook is the setup tool, and `run_detection.py` does the detection. They share one file, `ripples_config.json`, which holds every setting and the calibration.

- **Cell 0** pauses the background detection so the notebook can use the camera.
- **Cell 11** saves `ripples_config.json` and starts `run_detection.py` as a background service. The service runs without Jupyter, a browser or a remote-desktop session. It starts at every boot, restarts 5 seconds after a crash, and reconnects the camera if it is unplugged.
- **Cell 12** shows whether the service is running and its recent log.

Keep `run_detection.py` in the same folder as the notebook. The first time you run Cell 11, it may ask you to run `sudo loginctl enable-linger <user>` once in a terminal, so the service can start at boot without anyone logging in. After Cell 11, shut down the notebook kernel to free memory for the service.

The same commands work in a terminal, without sudo:

| Task | Command |
| --- | --- |
| Start or restart with the saved config | `python3 run_detection.py start` |
| Stop it, e.g. to use the camera in the notebook | `python3 run_detection.py stop` |
| Show status and recent log | `python3 run_detection.py status` |
| Stop it and don't start it at boot | `python3 run_detection.py disable` |

If the config is missing or incomplete (for example, `RING_DIAMETER_CM` isn't set), the service stops and logs the reason instead of retrying. Save the config again from Cell 11 to start it.

#### Re-aiming vs. recalibrating

- **Re-aiming** (the camera was bumped, same view): open `camera_positioning.ipynb`. It pauses detection, shows the live feed with the saved pillar positions and the calibration photo overlaid, and resumes detection when you're done. It needs no setup and doesn't change any settings.
- **Recalibrating** (new view, new zoom, or the pillars can't be lined up): use the camera notebook. Run Cells 0, 1, 2, 2b and 2c, aim with 2d, mark the pillars in Cell 4, then save and restart with Cell 11.

#### Memory on a 2 GB Jetson Nano

- Keep only one notebook kernel running, and shut it down when you're done. Each kernel that has loaded YOLO holds several hundred MB.
- If Cell 11 fails with `Cannot allocate memory`, the config has already been saved. Shut down the kernel and run `python3 run_detection.py start` in a terminal.
- Avoid opening Jupyter in a browser on the Jetson itself, or keep remote-desktop sessions short. Use a browser on another computer at `http://<jetson IP>:8888/lab` instead.

#### OSC output

| OSC address | Value |
| --- | --- |
| `/pillars/state` | One 0 or 1 per pillar |
| `/pillar/N/triggered` | 0 or 1 |
| `/pillar/N/distance` | Distance to the nearest person in cm, or -1 if nobody is detected |

## Gallery

![Pillar ring at dusk](https://awe-portfolio-assets.s3.us-east-1.amazonaws.com/ripples-in-time/20260216-dscf0052.jpg)
![Visitors interacting with the installation](https://awe-portfolio-assets.s3.us-east-1.amazonaws.com/ripples-in-time/20260221-20260221-dscf0251-hdr.jpg)
![Ripples in Time at night](https://awe-portfolio-assets.s3.us-east-1.amazonaws.com/ripples-in-time/20260319-20260319-dscf0596-hdr.jpg)

More on [Instagram](https://www.instagram.com/p/DVltK6ak16C/).

## Technologies

- **YOLOv8** (Ultralytics) for person detection
- **OpenCV** for capture, visualization, ROI tooling, and ground-plane correction
- **OSC** (python-osc) for sending pillar triggers to **TouchDesigner**
- **NVIDIA Jetson Nano** with optional **TensorRT** acceleration
- **systemd** user service for unattended running on the Jetson
- Addressable LED lighting and pixel mapping across the pillar ring (lighting system in a separate component)

## Credits

- **Artist Collective:** Gathering
- **Role:** Creative Technologist, AI/ML Engineer, Software Engineer & Collaborating Artist
- Presented at *Lumière: The Art of Light*, Trillium Park, Ontario Place
