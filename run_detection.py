#!/usr/bin/env python3
"""
Ripples in Time — background pillar-ring detection for the Jetson Nano.

The pillar-ring notebook is the setup tool: its last cell saves every setting
and the calibration to ripples_config.json and starts this program as a
background service. The service starts at boot and restarts 5 seconds after a
crash, so it does not depend on Jupyter, a browser or a remote-desktop session.

Commands (run from the notebook or a terminal, no sudo needed):
    python3 run_detection.py start    install/update the service and (re)start it
    python3 run_detection.py stop     stop it, e.g. to use the camera in the notebook
    python3 run_detection.py status   show whether it is running and the recent log
    python3 run_detection.py disable  stop it and don't start it at boot
    python3 run_detection.py check    validate ripples_config.json without running
    python3 run_detection.py          run detection in this terminal (what the service runs)

One-time setup so the service can start at boot without anyone logging in:
    sudo loginctl enable-linger $USER
"""

import argparse
import getpass
import json
import logging
import logging.handlers
import os
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG_FILE = os.path.join(HERE, 'ripples_config.json')
LOG_FILE = os.path.join(HERE, 'ripples_detection.log')
SERVICE = 'ripples-detection'
UNIT_PATH = os.path.expanduser(f'~/.config/systemd/user/{SERVICE}.service')

CAMERA_RETRY_SECONDS = 5     # wait between attempts to open the camera
MAX_FAILED_READS     = 30    # reopen the camera after this many failed reads
STATUS_EVERY_SECONDS = 60    # how often to log that the loop is alive
CONFIG_ERROR         = 2     # exit code the service does not restart on

log = logging.getLogger('ripples')


class ConfigError(Exception):
    pass


def setup_logging(to_file):
    fmt = logging.Formatter('%(asctime)s %(message)s', '%Y-%m-%d %H:%M:%S')
    handlers = [logging.StreamHandler(sys.stdout)]
    if to_file:
        handlers.append(logging.handlers.RotatingFileHandler(
            LOG_FILE, maxBytes=1_000_000, backupCount=2))
    for h in handlers:
        h.setFormatter(fmt)
        log.addHandler(h)
    log.setLevel(logging.INFO)


# ─── Configuration ───────────────────────────────────────────────────────────

def load_config(path):
    import cv2
    import numpy as np

    if not os.path.exists(path):
        raise ConfigError(f'{path} not found. Run the last cell of the notebook to save it.')
    with open(path) as f:
        cfg = json.load(f)

    required = ['camera', 'zoom', 'touchdesigner', 'detection',
                'ring_diameter_cm', 'pillar_pixels', 'frame_shape']
    missing = [k for k in required if k not in cfg]
    if missing:
        raise ConfigError(f'{path} is missing {missing}. Save it again from the notebook.')
    if not cfg['ring_diameter_cm'] or cfg['ring_diameter_cm'] <= 0:
        raise ConfigError('RING_DIAMETER_CM is not set. Set it in Cell 2 and save again.')

    pillars = np.array(cfg['pillar_pixels'], dtype=np.float32)
    n = len(pillars)
    if n < 4:
        raise ConfigError('Need at least 4 marked pillars. Redo Cell 4.')
    angles = 2 * np.pi * np.arange(n) / n
    radius = cfg['ring_diameter_cm'] / 2
    world = np.column_stack((radius * np.cos(angles), radius * np.sin(angles))).astype(np.float32)
    H, _ = cv2.findHomography(pillars, world, 0)
    if H is None:
        raise ConfigError('Could not compute the ground mapping. Redo Cell 4.')
    ground = cv2.perspectiveTransform(pillars.reshape(-1, 1, 2), H).reshape(-1, 2)

    cfg['_homography'] = H
    cfg['_pillar_ground'] = ground
    cfg['_ground_error'] = float(np.linalg.norm(ground - world, axis=1).max())
    return cfg


# ─── Camera ──────────────────────────────────────────────────────────────────

class Camera:
    def __init__(self, cfg):
        self.cam = cfg['camera']
        self.zoom = cfg['zoom']
        self.expected = tuple(cfg['frame_shape'][:2])   # (h, w) after zoom
        self.cap = None
        self.warned_size = False

    def _apply_controls(self, index):
        for name, value in self.cam.get('controls', {}).items():
            try:
                result = subprocess.run(
                    ['v4l2-ctl', '-d', f'/dev/video{index}', f'--set-ctrl={name}={value}'],
                    capture_output=True, text=True, timeout=5)
                if result.returncode != 0:
                    log.info(f'Could not set {name}={value}: {result.stderr.strip()}')
            except (OSError, subprocess.SubprocessError) as e:
                log.info(f'Could not set {name}={value}: {e}')

    def open(self):
        import cv2
        for idx in dict.fromkeys([self.cam['index'], 0, 1, 2, 3, 4, 5]):
            cap = cv2.VideoCapture(idx, cv2.CAP_V4L2)
            if not cap.isOpened():
                cap.release()
                continue
            for fourcc in self.cam['formats']:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.cam['width'])
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.cam['height'])
                cap.set(cv2.CAP_PROP_FPS, self.cam['fps'])
                for _ in range(10):
                    ret, frame = cap.read()
                    if ret and frame is not None and frame.size > 0:
                        self._apply_controls(idx)
                        self.cap = cap
                        log.info(f'Camera ready: /dev/video{idx} {frame.shape[1]}x{frame.shape[0]} '
                                 f'{fourcc}, zoom {self.zoom["factor"]}x')
                        return True
                    time.sleep(0.1)
            cap.release()
        return False

    def read(self):
        import cv2
        ret, frame = self.cap.read()
        if not ret or frame is None:
            return None
        z = self.zoom['factor']
        if z > 1:
            h, w = frame.shape[:2]
            cw, ch = int(w / z), int(h / z)
            x = min(max(int(w * self.zoom['center_x']) - cw // 2, 0), w - cw)
            y = min(max(int(h * self.zoom['center_y']) - ch // 2, 0), h - ch)
            frame = frame[y:y + ch, x:x + cw]
        if self.cam.get('flip') is not None:
            frame = cv2.flip(frame, self.cam['flip'])
        if frame.shape[:2] != self.expected and not self.warned_size:
            log.info(f'WARNING: frames are {frame.shape[1]}x{frame.shape[0]} but the calibration '
                     f'was made at {self.expected[1]}x{self.expected[0]}. Pillar positions will be '
                     'wrong. Check the camera and zoom, or recalibrate.')
            self.warned_size = True
        return frame

    def release(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None


# ─── OSC ─────────────────────────────────────────────────────────────────────

class Osc:
    """OSC sender that logs network errors instead of crashing."""

    def __init__(self, ip, port):
        from pythonosc import udp_client
        self.client = udp_client.SimpleUDPClient(ip, port)
        self.last_error = 0

    def _send(self, address, value):
        try:
            self.client.send_message(address, value)
        except OSError as e:
            if time.time() - self.last_error > STATUS_EVERY_SECONDS:
                log.info(f'OSC send failed ({e}); is the network up? Will keep trying.')
                self.last_error = time.time()

    def send(self, states, distances):
        self._send('/pillars/state', states)
        for i, (s, d) in enumerate(zip(states, distances)):
            self._send(f'/pillar/{i + 1}/triggered', s)
            self._send(f'/pillar/{i + 1}/distance', float(d))

    def all_off(self, n):
        self.send([0] * n, [-1.0] * n)


# ─── Detection ───────────────────────────────────────────────────────────────

def pillar_states(results, cfg):
    import cv2
    import numpy as np

    conf_min = cfg['detection']['yolo_conf']
    trigger = cfg['detection']['trigger_distance_cm']
    ground = cfg['_pillar_ground']
    n = len(ground)

    feet = []
    for result in results:
        for box in result.boxes:
            if int(box.cls[0]) != 0 or float(box.conf[0]) < conf_min:
                continue
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            feet.append(((x1 + x2) / 2, y2))   # bottom-center = feet

    if not feet:
        return [0] * n, [-1.0] * n, 0
    feet = cv2.perspectiveTransform(
        np.array(feet, dtype=np.float32).reshape(-1, 1, 2), cfg['_homography']).reshape(-1, 2)
    distances = [float(np.linalg.norm(feet - p, axis=1).min()) for p in ground]
    states = [1 if d <= trigger else 0 for d in distances]
    return states, distances, len(feet)


def run_camera(camera, model, osc, cfg):
    """Run detection until the camera stops delivering frames."""
    det = cfg['detection']
    interval = 1.0 / det['target_fps']
    prev = None
    failed = frames = 0
    last_status = time.time()

    while failed < MAX_FAILED_READS:
        t0 = time.time()
        frame = camera.read()
        if frame is None:
            failed += 1
            time.sleep(0.1)
            continue
        failed = 0

        results = model(frame, verbose=False, classes=[0], imgsz=det['yolo_imgsz'])
        states, distances, people = pillar_states(results, cfg)
        osc.send(states, distances)

        if states != prev:
            on = [i + 1 for i, s in enumerate(states) if s]
            log.info(f'Triggered pillars: {on}' if on else 'All pillars clear')
            prev = states
        frames += 1
        if time.time() - last_status >= STATUS_EVERY_SECONDS:
            log.info(f'Running: {frames / (time.time() - last_status):.1f} fps, '
                     f'{people} person(s) in view')
            frames, last_status = 0, time.time()

        sleep = interval - (time.time() - t0)
        if sleep > 0:
            time.sleep(sleep)

    log.info('Camera stopped sending frames; reopening it.')
    osc.all_off(len(cfg['_pillar_ground']))


def on_sigterm(signum, frame):
    # systemd stops services with SIGTERM; exit cleanly so pillars switch off.
    raise SystemExit(0)


def run(config_path):
    signal.signal(signal.SIGTERM, on_sigterm)
    os.chdir(HERE)
    try:
        cfg = load_config(config_path)
    except ConfigError as e:
        log.info(f'CONFIG ERROR: {e}')
        log.info('The service will not restart until the config is saved again from the notebook.')
        sys.exit(CONFIG_ERROR)

    n = len(cfg['_pillar_ground'])
    td = cfg['touchdesigner']
    log.info(f'Config saved {cfg.get("saved_at", "?")} from {cfg.get("saved_from", "?")}: '
             f'{n} pillars, ring {cfg["ring_diameter_cm"]} cm, '
             f'ground error {cfg["_ground_error"]:.1f} cm')
    if cfg['_ground_error'] > 30:
        log.info('WARNING: large calibration error; re-mark the pillars in Cell 4.')

    from ultralytics import YOLO
    log.info(f'Loading {cfg["detection"]["yolo_model"]} ...')
    model = YOLO(cfg['detection']['yolo_model'])
    osc = Osc(td['ip'], td['port'])
    log.info(f'Sending OSC to {td["ip"]}:{td["port"]}')

    camera = Camera(cfg)
    try:
        while True:
            if not camera.open():
                log.info(f'No camera found; retrying in {CAMERA_RETRY_SECONDS} s.')
                time.sleep(CAMERA_RETRY_SECONDS)
                continue
            try:
                run_camera(camera, model, osc, cfg)
            finally:
                camera.release()
    except KeyboardInterrupt:
        pass
    finally:
        osc.all_off(n)
        log.info('Stopped; pillars switched off.')


# ─── Service control ─────────────────────────────────────────────────────────

def systemctl(*args, check=True):
    env = dict(os.environ)
    runtime = f'/run/user/{os.getuid()}'
    env.setdefault('XDG_RUNTIME_DIR', runtime)
    env.setdefault('DBUS_SESSION_BUS_ADDRESS', f'unix:path={runtime}/bus')
    result = subprocess.run(['systemctl', '--user', *args], capture_output=True, text=True, env=env)
    if check and result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip())
    return result


def linger_enabled():
    return os.path.exists(f'/var/lib/systemd/linger/{getpass.getuser()}')


def linger_help():
    print('The service needs a one-time setup so it can start at boot without anyone logging in.')
    print('Open a terminal on the Jetson (in Jupyter: File → New → Terminal) and run:')
    print(f'    sudo loginctl enable-linger {getpass.getuser()}')
    print('Then run this again.')


def write_unit():
    unit = f"""[Unit]
Description=Ripples in Time pillar-ring detection
# Never stop retrying after repeated crashes
StartLimitIntervalSec=0

[Service]
Type=simple
WorkingDirectory={HERE}
ExecStart={sys.executable} -u {os.path.abspath(__file__)} run {CONFIG_FILE}
Environment=PYTHONUNBUFFERED=1
Restart=always
RestartSec=5
# A config error (exit code 2) stops the service instead of looping.
RestartPreventExitStatus=2
TimeoutStopSec=10

[Install]
WantedBy=default.target
"""
    os.makedirs(os.path.dirname(UNIT_PATH), exist_ok=True)
    with open(UNIT_PATH, 'w') as f:
        f.write(unit)


def cmd_start():
    try:
        load_config(CONFIG_FILE)
    except ConfigError as e:
        print(f'Not started: {e}')
        return 1
    if not linger_enabled():
        linger_help()
        return 1
    try:
        write_unit()
        systemctl('daemon-reload')
        systemctl('enable', SERVICE)
        systemctl('restart', SERVICE)
    except RuntimeError as e:
        print(f'Could not start the service: {e}')
        if 'bus' in str(e).lower():
            linger_help()
        return 1
    time.sleep(3)
    print('Started. It runs at every boot and restarts 5 s after a crash.')
    return cmd_status()


def cmd_stop():
    if not os.path.exists(UNIT_PATH):
        print('Service not installed; nothing to stop.')
        return 0
    try:
        systemctl('stop', SERVICE)
    except RuntimeError as e:
        print(f'Could not stop the service: {e}')
        return 1
    print('Stopped; the camera is free. It still starts at the next boot.')
    return 0


def cmd_disable():
    if not os.path.exists(UNIT_PATH):
        print('Service not installed.')
        return 0
    try:
        systemctl('disable', '--now', SERVICE)
    except RuntimeError as e:
        print(f'Could not disable the service: {e}')
        return 1
    print('Stopped and disabled; it will not start at boot.')
    return 0


def cmd_status(lines=20):
    if not os.path.exists(UNIT_PATH):
        print('Service not installed. Save the config from the notebook to install it.')
    else:
        state = systemctl('is-active', SERVICE, check=False).stdout.strip() or 'unknown'
        boot = systemctl('is-enabled', SERVICE, check=False).stdout.strip() or 'unknown'
        print(f'Service: {state} (at boot: {boot})')
        if not linger_enabled():
            print('WARNING: it will not start at boot until linger is enabled.')
            linger_help()
    if os.path.exists(LOG_FILE):
        with open(LOG_FILE) as f:
            tail = f.readlines()[-lines:]
        print(f'\nLast {len(tail)} log lines ({LOG_FILE}):')
        print(''.join(tail), end='')
    return 0


def cmd_check():
    try:
        cfg = load_config(CONFIG_FILE)
    except ConfigError as e:
        print(f'Config problem: {e}')
        return 1
    print(f'Config OK: {len(cfg["_pillar_ground"])} pillars, '
          f'ground error {cfg["_ground_error"]:.1f} cm')
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', nargs='?', default='run',
                        choices=['run', 'start', 'stop', 'status', 'disable', 'check'])
    parser.add_argument('config', nargs='?', default=CONFIG_FILE)
    args = parser.parse_args()

    if args.command == 'run':
        setup_logging(to_file=True)
        run(args.config)
        return 0
    return {'start': cmd_start, 'stop': cmd_stop, 'status': cmd_status,
            'disable': cmd_disable, 'check': cmd_check}[args.command]()


if __name__ == '__main__':
    sys.exit(main())
