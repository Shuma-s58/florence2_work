"""Optional Jetson C1 publisher. One camera reader shared by all clients."""
import argparse
import threading
import time

import cv2
from flask import Flask, Response

app = Flask(__name__)
changed = threading.Condition()
latest = None


def reader(device):
    global latest
    seq = 0
    while True:
        camera = cv2.VideoCapture(device)
        try:
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            camera.set(cv2.CAP_PROP_FPS, 30)
            camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            while camera.isOpened():
                ok, frame = camera.read()
                stamp = time.time_ns()
                if not ok:
                    break
                ok, encoded = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if ok:
                    seq += 1
                    with changed:
                        latest = seq, stamp, encoded.tobytes()
                        changed.notify_all()
        finally:
            camera.release()
        time.sleep(1)


def frames():
    previous = 0
    while True:
        with changed:
            if not changed.wait_for(lambda: latest and latest[0] > previous, timeout=3):
                return
            previous, stamp, jpeg = latest
        header = ('--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {}\r\n'
                  'X-Frame-Id: {}\r\nX-Capture-Stamp-Ns: {}\r\n\r\n')
        yield header.format(len(jpeg), previous, stamp).encode() + jpeg + b'\r\n'


@app.route('/video')
def video():
    return Response(frames(), content_type='multipart/x-mixed-replace; boundary=frame')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--camera', type=int, default=4)
    args = parser.parse_args()
    threading.Thread(target=reader, args=(args.camera,), daemon=True).start()
    app.run(host='0.0.0.0', port=8000, threaded=True)
