"""Request-driven C1 capture. Camera and request timestamps share Jetson's clock."""
import json
import threading
import time
from collections import OrderedDict
from concurrent.futures import Future, TimeoutError
from http.client import HTTPException, parse_headers
from urllib.request import Request, urlopen

PURPOSES = ('reference', 'outbound', 'return', 'correction', 'verify')
MAX_JPEG = 8 * 1024 * 1024


def read_frame(url, requested, deadline):
    """Reconnect on transport errors and skip old frames, including buffered MJPEG."""
    started = time.monotonic_ns()
    while time.monotonic() < deadline:
        try:
            request = Request(url, headers={'Cache-Control': 'no-cache'})
            with urlopen(request, timeout=max(.01, min(2, deadline - time.monotonic()))) as response:
                headers = response.headers
                stream = headers.get_content_type() == 'multipart/x-mixed-replace'
                if stream:
                    boundary = ('--' + headers.get_boundary('frame')).encode('ascii')
                while time.monotonic() < deadline:
                    if stream:
                        line = response.readline(1024)
                        if not line:
                            break
                        if line.strip() != boundary:
                            continue
                        headers = parse_headers(response)
                    try:
                        seq = int(headers.get('X-Frame-Id', ''))
                        stamp = int(headers.get('X-Capture-Stamp-Ns', ''))
                        size = int(headers.get('Content-Length', ''))
                    except ValueError:
                        raise ValueError('invalid_camera_headers') from None
                    if (seq < 0 or stamp <= 0 or not 0 < size <= MAX_JPEG
                            or headers.get_content_type() != 'image/jpeg'):
                        raise ValueError('invalid_camera_headers')
                    jpeg = response.read(size)
                    if len(jpeg) != size:
                        raise OSError('short frame')
                    if stamp - requested > time.monotonic_ns() - started + 1_000_000_000:
                        raise ValueError('future_timestamp')
                    if stamp > requested:
                        return seq, stamp, jpeg
                    if not stream:
                        break
        except (OSError, HTTPException):
            pass
        time.sleep(.05)
    raise TimeoutError('timeout')


class CaptureService:
    def __init__(self, latest, url, infer, timeout):
        self.latest = latest
        self.source = latest.read()[0]['source_id']
        self.url = url
        self.infer = infer
        self.timeout = timeout
        self.lock = threading.Lock()
        self.cache = OrderedDict()
        self.busy = False

    def capture(self, data):
        rid = data.get('request_id')
        stamp = data.get('requested_stamp_ns')
        base = dict(request_id=rid if isinstance(rid, str) else None, source_id=self.source, valid=False)
        if (not isinstance(rid, str) or not rid.strip() or len(rid) > 256
                or type(stamp) is not int or stamp <= 0
                or data.get('purpose') not in PURPOSES):
            return 400, dict(base, reason='invalid_request')
        key = (stamp, data['purpose'])
        with self.lock:
            if rid in self.cache:
                original, future, deadline = self.cache[rid]
                if original != key:
                    return 409, dict(base, reason='request_id_conflict')
            elif self.busy:
                return 503, dict(base, reason='busy')
            else:
                self.busy = True
                deadline = time.monotonic() + self.timeout
                future = Future()
                self.cache[rid] = (key, future, deadline)
                if len(self.cache) > 128:
                    self.cache.popitem(last=False)
                threading.Thread(target=self._run, daemon=True,
                                 args=(base.copy(), stamp, deadline, future)).start()
        try:
            return 200, future.result(timeout=max(0, deadline - time.monotonic()))
        except TimeoutError:
            with self.lock:
                if not future.done():
                    future.set_result(dict(base, reason='timeout'))
                return 200, future.result()

    def _run(self, result, stamp, deadline, future):
        jpeg = None
        try:
            seq, captured, raw = read_frame(self.url, stamp, deadline)
            result.update(frame_id=seq, capture_stamp_ns=captured)
            if time.monotonic() < deadline:
                jpeg, fields = self.infer(raw)
                json.dumps(fields, allow_nan=False)
                result.update(fields)
                if not result['valid']:
                    result['reason'] = 'no_valid_pillar_pair'
        except (TimeoutError, ValueError) as exc:
            result.update(valid=False, reason=str(exc))
        except Exception as exc:
            print('Capture failed:', exc, flush=True)
            result.update(valid=False, reason='inference_failed')
        finally:
            with self.lock:
                self.busy = False
                if future.done() or time.monotonic() >= deadline:
                    result = dict(request_id=result['request_id'], source_id=self.source,
                                  valid=False, reason='timeout')
                    jpeg = None
                self.latest.set(jpeg=jpeg, status='ok', **result)
                if not future.done():
                    future.set_result(result)
