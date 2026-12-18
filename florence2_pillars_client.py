#!/usr/bin/env python3
"""Jetson: display only the latest annotated inference image over HTTP."""
import argparse
import os
import threading
import time
from urllib.request import urlopen

SERVER = 'http://192.168.1.100:8000/video'
STALE_SECONDS = 5.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--server', default=os.environ.get('FLORENCE_SERVER', SERVER))
    args = parser.parse_args()
    import cv2
    import numpy as np
    stop = threading.Event()
    lock = threading.Lock()
    state = [None, 0., 0., 'Connecting']

    def receive():
        while not stop.is_set():
            try:
                with urlopen(args.server, timeout=15) as response:
                    while not stop.is_set():
                        line = response.readline(8192)
                        if not line:
                            raise EOFError('Stream closed')
                        if line.strip() != b'--frame':
                            continue
                        headers = {}
                        while True:
                            line = response.readline(8192)
                            if not line:
                                raise EOFError('Incomplete header')
                            if line in (b'\r\n', b'\n'):
                                break
                            name, value = line.decode('ascii').split(':', 1)
                            headers[name.lower()] = value.strip()
                        size = int(headers['content-length'])
                        if not 0 < size <= 8 * 1024 * 1024:
                            raise ValueError('Invalid JPEG size')
                        body = response.read(size)
                        if len(body) != size:
                            raise EOFError('Incomplete JPEG')
                        image = cv2.imdecode(np.frombuffer(body, dtype=np.uint8), cv2.IMREAD_COLOR)
                        if image is None:
                            raise ValueError('Invalid JPEG')
                        with lock:
                            state[:] = [image, 0., time.monotonic(), '']
            except Exception as exc:
                with lock:
                    state[:] = [None, 0., 0., str(exc)]
                stop.wait(.5)

    threading.Thread(target=receive, daemon=True).start()
    window = 'Florence-2 remote result'
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    try:
        while True:
            with lock:
                image, age, received, error = state
            if image is None or age + time.monotonic() - received > STALE_SECONDS:
                canvas = np.zeros((480, 640, 3), dtype=np.uint8)
                msg = 'Waiting / disconnected: ' + error if image is None else 'STALE - waiting for fresh inference'
                cv2.putText(canvas, msg[:75], (10, 40), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 180, 255), 1)
            else:
                canvas = image
            cv2.imshow(window, canvas)
            if cv2.waitKey(30) & 255 in (27, ord('q'), ord('Q')) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        stop.set()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
