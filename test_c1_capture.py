import json
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.request import Request, urlopen

import cv2
import numpy as np

from c1_capture import CaptureService
from florence2_pillars_server import Latest, handler_for, infer_frame


class Camera(BaseHTTPRequestHandler):
    def do_GET(self):
        self.server.reads += 1
        if self.server.reads == 1:
            self.send_error(503)
            return
        self.send_response(200)
        if self.path == '/legacy':
            self.send_header('Content-Type', 'image/jpeg')
            self.end_headers()
            return
        self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
        self.end_headers()
        for stamp in (99, 100, 101):
            self.wfile.write(('--frame\r\nContent-Type: image/jpeg\r\nContent-Length: 1\r\n'
                              'X-Frame-Id: {0}\r\nX-Capture-Stamp-Ns: {0}\r\n\r\nx\r\n'
                              .format(stamp)).encode())

    def log_message(self, *args):
        pass


class CaptureTest(unittest.TestCase):
    def serve(self, handler):
        server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        threading.Thread(target=server.serve_forever, args=(.02,), daemon=True).start()
        server.reads = 0
        return server, 'http://127.0.0.1:{}'.format(server.server_port)

    def setUp(self):
        self.camera, url = self.serve(Camera)
        self.latest = Latest()
        self.data = dict(request_id='a', purpose='reference', requested_stamp_ns=100)
        self.service = CaptureService(self.latest, url + '/video', self.infer, 2)

    def infer(self, raw):
        class Detector:
            def detect(self, image, tokens):
                return [dict(id=i, bbox=[x, 5, x+10, 50])
                        for i, x in enumerate((10, 80))]
        return infer_frame(Detector(), np.zeros((60, 100, 3), np.uint8))

    def test_http_reconnect_freshness_and_replay(self):
        _, url = self.serve(handler_for(self.latest, self.service))
        req = Request(url + '/capture', data=json.dumps(self.data).encode())
        with urlopen(req, timeout=3) as response:
            result = json.load(response)
        self.assertTrue(result['valid'], result)
        self.assertEqual(result['capture_stamp_ns'], 101)
        self.assertEqual(result['frame_id'], 101)
        self.assertEqual(result['offset_m'], 0)
        self.assertAlmostEqual(result['range_m'], 6.6)
        with urlopen(req, timeout=3) as response:
            self.assertEqual(json.load(response), result)
        self.assertEqual(self.camera.reads, 2)
        self.assertEqual(self.service.capture(dict(self.data, purpose='verify'))[0], 409)
        with urlopen(url + '/image') as response:
            self.assertEqual(response.read(2), b'\xff\xd8')

    def test_missing_metadata(self):
        self.service.url = self.service.url.replace('/video', '/legacy')
        result = self.service.capture(self.data)[1]
        self.assertFalse(result['valid'])
        self.assertEqual(result['reason'], 'invalid_camera_headers')

    def test_invalid(self):
        self.assertEqual(self.service.capture(dict(self.data, requested_stamp_ns=True))[0], 400)
        self.assertEqual(self.camera.reads, 0)
        self.service.infer = lambda raw: (b'x', dict(valid=False))
        result = self.service.capture(self.data)[1]
        self.assertEqual(result['reason'], 'no_valid_pillar_pair')
        self.assertEqual(result['request_id'], 'a')

    def test_timeout_and_busy(self):
        entered = threading.Event()
        release = threading.Event()

        def slow(raw):
            entered.set()
            release.wait(2)
            return self.infer(raw)

        self.service.infer = slow
        self.service.timeout = .4
        worker = threading.Thread(target=self.service.capture, args=(self.data,))
        worker.start()
        self.assertTrue(entered.wait(1))
        self.assertEqual(self.service.capture(dict(self.data, request_id='b'))[0], 503)
        self.assertEqual(self.service.capture(self.data)[1]['reason'], 'timeout')
        release.set()
        worker.join()
        for _ in range(100):
            if not self.service.busy:
                break
            time.sleep(.01)
        self.assertEqual(self.latest.read()[0]['reason'], 'timeout')
        self.assertEqual(self.camera.reads, 2)
