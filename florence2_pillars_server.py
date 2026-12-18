#!/usr/bin/env python3
"""PC: publish annotated JPEG and detection JSON over HTTP."""
import argparse
import json
import ipaddress
import subprocess
import socket
import threading
import time
import uuid
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODEL = 'florence-community/Florence-2-base'
PORT = 8000

def local_ipv4_addresses():
    """Enumerate active IPv4 interfaces on Ubuntu without external traffic."""
    addresses = set()
    try:
        output = subprocess.check_output(
            ['ip', '-j', '-4', 'addr', 'show', 'up'],
            text=True, timeout=3)
        for interface in json.loads(output):
            for entry in interface.get('addr_info', []):
                address = ipaddress.IPv4Address(entry['local'])
                if not address.is_loopback and not address.is_link_local:
                    addresses.add((interface['ifname'], str(address)))
    except (OSError, ValueError, KeyError, subprocess.SubprocessError):
        try:
            for value in socket.gethostbyname_ex(socket.gethostname())[2]:
                address = ipaddress.IPv4Address(value)
                if not address.is_loopback and not address.is_link_local:
                    addresses.add(('hostname', str(address)))
        except OSError:
            pass
    return sorted(addresses, key=lambda item: (not item[0].startswith(('wl', 'wifi')), item))


def print_startup(camera, port):
    print('========== Florence-2 Server ==========', flush=True)
    print('Camera : {}'.format(camera), flush=True)
    print('Model  : {}'.format(MODEL), flush=True)
    print('Device : CUDA / FP16', flush=True)
    print('Port   : {}'.format(port), flush=True)
    addresses = local_ipv4_addresses()
    for interface, address in addresses:
        print('\nInterface: {}'.format(interface), flush=True)
        print('Stream URL: http://{}:{}/video'.format(address, port), flush=True)
        print('Image URL: http://{}:{}/image'.format(address, port), flush=True)
        print('JSON URL : http://{}:{}/result'.format(address, port), flush=True)
    if not addresses:
        print('No LAN IPv4 detected. Check Wi-Fi and run hostname -I.', flush=True)
    print('Local URL: http://127.0.0.1:{}/video'.format(port), flush=True)
    print('Waiting for first inference result...', flush=True)
    print('=======================================', flush=True)


class Latest:
    def __init__(self):
        self.lock = threading.Condition()
        self.jpeg = None
        self.value = {'status': 'loading', 'valid': False, 'source_id': str(uuid.uuid4())}
    def set(self, jpeg=None, **data):
        with self.lock:
            self.jpeg = jpeg
            self.value = dict(data, source_id=self.value['source_id'])
            self.lock.notify_all()
    def next_frame(self, previous):
        with self.lock:
            self.lock.wait_for(lambda: self.value.get('status') == 'error' or (self.jpeg is not None and self.value.get('frame_id') != previous), timeout=2)
            return dict(self.value), self.jpeg
    def read(self):
        with self.lock:
            return dict(self.value), self.jpeg


def handler_for(latest, capture=None):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path != '/capture' or capture is None:
                self.send_error(404)
                return
            self.connection.settimeout(10)
            try:
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size <= 8192:
                    raise ValueError
                data = json.loads(self.rfile.read(size))
                if not isinstance(data, dict):
                    raise ValueError
            except (ValueError, RecursionError, OSError):
                status, result = 400, dict(valid=False, reason='invalid_json')
            else:
                status, result = capture.capture(data)
            body = json.dumps(result, allow_nan=False).encode()
            self.send_response(status)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def stream(self):
            self.connection.settimeout(10)
            self.send_response(200)
            self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
            self.send_header('Cache-Control', 'no-store, no-cache, must-revalidate')
            self.end_headers()
            previous = None
            try:
                while True:
                    data, jpeg = latest.next_frame(previous)
                    if data.get('status') == 'error':
                        break
                    seq = data.get('frame_id')
                    if jpeg is None or seq == previous:
                        continue
                    header = ('--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {}\r\nX-Frame-Id: {}\r\n\r\n'.format(len(jpeg), seq)).encode('ascii')
                    self.wfile.write(header + jpeg + b'\r\n')
                    self.wfile.flush()
                    previous = seq
            except OSError:
                pass
        def do_GET(self):
            if self.path == '/video':
                self.stream()
                return
            if self.path not in ('/result', '/image'):
                self.send_error(404)
                return
            data, jpeg = latest.read()
            data['age_s'] = (max(0, time.monotonic() - data.pop('_capture_monotonic'))
                             if '_capture_monotonic' in data else None)
            if self.path == '/image':
                if jpeg is None:
                    self.send_error(503, 'No inference result')
                    return
                body, content_type = jpeg, 'image/jpeg'
            else:
                body, content_type = json.dumps(data, allow_nan=False).encode('utf-8'), 'application/json'
            self.send_response(200)
            self.send_header('Content-Type', content_type)
            self.send_header('X-Frame-Id', str(data.get('frame_id', 0)))
            self.send_header('X-Source-Id', data['source_id'])
            self.send_header('X-Age-Seconds', str(data['age_s'] or 0))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        def log_message(self, *args):
            pass
    return Handler


def draw_result(cv2, frame, regions, estimate, elapsed):
    output = frame.copy()
    for region in regions:
        x1, y1, x2, y2 = map(int, region["bbox"])
        cv2.rectangle(output, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(output, "Pillar {}".format(region["id"]),
                    (x1, max(18, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (0, 255, 0), 2)
    lines = ["Pillars: {} | Inference: {:.2f} s".format(len(regions), elapsed)]
    if estimate.get("valid"):
        lines.append("Range: {:.2f} m | Offset: {:+.2f} m".format(
            estimate["range_m"], estimate["offset_m"]))
    else:
        lines.append("No valid pillar pair")
    for i, line in enumerate(lines):
        pos = (8, 24 + 24 * i)
        cv2.putText(output, line, pos, cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 0), 4)
        cv2.putText(output, line, pos, cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1)
    return output


def infer_frame(detector, frame, prompt=None):
    import cv2
    from PIL import Image
    from florence2_pillars_image import estimate_pillars

    start = time.monotonic()
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    regions = detector.detect(image, 256, prompt) if prompt else detector.detect(image, 256)
    estimate = estimate_pillars(regions, image.size, .66, 700.)
    elapsed = time.monotonic() - start
    annotated = draw_result(cv2, frame, regions, estimate, elapsed)
    ok, encoded = cv2.imencode('.jpg', annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
    if not ok:
        raise RuntimeError('JPEG encoding failed')
    return encoded.tobytes(), dict(image_size=list(image.size), candidate_count=len(regions),
                                   regions=regions, inference_time_s=elapsed, **estimate)


def make_capture(latest, args):
    import cv2
    import numpy as np
    from c1_capture import CaptureService
    from florence2_pillars_image import PillarDetector

    detector = PillarDetector(MODEL, 'cuda', 'float16')

    def infer(raw):
        frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError('invalid_jpeg')
        return infer_frame(detector, frame, args.prompt)

    return CaptureService(latest, args.c1_url, infer, args.capture_timeout)


def infer_loop(camera, latest, stop):
    import cv2
    from florence2_pillars_image import PillarDetector
    detector = PillarDetector(MODEL, 'cuda', 'float16')
    cap = cv2.VideoCapture(int(camera) if camera.isdecimal() else camera)
    try:
        if not cap.isOpened():
            raise RuntimeError('Cannot open camera: ' + camera)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        lock = threading.Lock()
        frames = [None]
        reader_failed = threading.Event()
        def reader():
            while not stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    reader_failed.set()
                    return
                with lock:
                    frames[0] = (time.monotonic(), time.time_ns(), frame)
        thread = threading.Thread(target=reader, daemon=True)
        thread.start()
        seq = 0
        previous = -1
        try:
            while not stop.is_set():
                if reader_failed.is_set():
                    raise RuntimeError('Camera read failed')
                with lock:
                    item = frames[0]
                if item is None or item[0] <= previous:
                    stop.wait(.02)
                    continue
                captured, stamp, frame = item
                previous = captured
                start = time.monotonic()
                jpeg, fields = infer_frame(detector, frame)
                seq += 1
                latest.set(jpeg=jpeg, status='ok', frame_id=seq, capture_stamp_ns=stamp,
                           _capture_monotonic=captured, **fields)
                regions = fields['regions']
                print('Frame {}: {} pillars, {:.2f}s'.format(seq, len(regions), time.monotonic()-start), flush=True)
                stop.wait(max(0, .1-(time.monotonic()-start)))
        finally:
            stop.set()
            thread.join(timeout=2)
    finally:
        cap.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument('--camera', help='Continuous inference (default camera 4 without network settings)')
    inputs.add_argument('--c1-url', help='Enable POST /capture with timestamped Jetson JPEG or MJPEG')
    parser.add_argument('--capture-timeout', type=float, default=15.)
    parser.add_argument('--prompt', default='Purple pillar.', help='C1 grounding prompt')
    args = parser.parse_args()
    if args.camera is None and args.c1_url is None:
        path = Path.home() / '.config' / 'robot_network.json'
        if path.exists():
            try:
                jetson = ipaddress.IPv4Address(json.loads(path.read_text())['jetson_ip'])
            except (ValueError, TypeError, KeyError, OSError) as exc:
                parser.error(f'{path}: invalid jetson_ip ({exc})')
            args.c1_url = f'http://{jetson}:8000/video'
        else:
            args.camera = '4'
    if not 0 < args.capture_timeout <= 300:
        parser.error('capture timeout must be in (0, 300]')
    latest = Latest()
    stop = threading.Event()
    capture = make_capture(latest, args) if args.c1_url else None
    server = ThreadingHTTPServer(('0.0.0.0', PORT), handler_for(latest, capture))
    def worker():
        try:
            infer_loop(args.camera, latest, stop)
        except Exception as exc:
            latest.set(status='error', valid=False, reason=str(exc))
            print('Error:', exc, flush=True)
    thread = threading.Thread(target=worker, daemon=True)
    print_startup(args.c1_url or args.camera, server.server_address[1])
    if capture:
        print('Ready for POST /capture', flush=True)
    else:
        thread.start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        server.server_close()
        if thread.is_alive():
            thread.join(timeout=5)

if __name__ == '__main__':
    main()
