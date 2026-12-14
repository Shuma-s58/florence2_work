#!/usr/bin/env python3
"""Read a USB camera every two seconds and detect two pillars.

Example:
    python florence2_pillars_camera.py --camera 0 --model ./Florence2-base-ms
Press Ctrl+C to stop. The model is loaded once and reused for every frame.
"""

import argparse
import json
import math
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

from florence2_pillars_image import (DEFAULT_MODEL, PillarDetector,
                                    PillarEstimatePublisher, estimate_pillars,
                                    positive_finite, save_result)


class RequestDrivenCamera:
    """Read continuously so a request uses a frame acquired afterwards."""

    def __init__(self, camera, output_dir, detector, max_new_tokens, publisher,
                 spacing, focal, count, request_topic):
        try:
            import cv2
            from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
        except ImportError as exc:
            raise RuntimeError("ROS 2 and OpenCV are required: {}".format(exc)) from exc
        self.cv2 = cv2
        self.capture = cv2.VideoCapture(camera_source(camera))
        if not self.capture.isOpened():
            self.capture.release()
            raise RuntimeError("Could not open USB camera: {}".format(camera))
        self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.output_dir = output_dir
        self.detector = detector
        self.max_new_tokens = max_new_tokens
        self.publisher = publisher
        self.spacing, self.focal, self.count = spacing, focal, count
        self.request_topic = request_topic
        self.source_id = str(uuid.uuid4())
        self.lock = threading.Lock()
        self.latest = self.pending = self.active_id = None
        self.cache = {}
        self.seen_ids = set()
        self.frame_id = self.completed = self.failures = 0
        self.running = True
        self.reader_error = None
        qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=10,
                         reliability=ReliabilityPolicy.RELIABLE,
                         durability=DurabilityPolicy.VOLATILE)
        self.subscription = publisher.node.create_subscription(
            publisher.String, self.request_topic, self.on_request, qos)
        self.reader = threading.Thread(target=self.read_frames, daemon=True)
        self.worker = None
        self.reader.start()

    def on_request(self, message):
        try:
            request = json.loads(message.data)
            request_id, stamp = request["request_id"], request["requested_stamp_ns"]
            if (not isinstance(request_id, str) or not request_id or
                    request.get("purpose") not in ("reference", "outbound", "return", "correction", "verify") or
                    isinstance(stamp, bool) or not isinstance(stamp, int) or
                    abs(time.time_ns() - stamp) > 90000000000):
                return
        except (ValueError, TypeError, KeyError):
            return
        with self.lock:
            if request_id in self.cache:
                result = self.cache[request_id]
            elif request_id == self.active_id or (self.pending and request_id == self.pending["request_id"]):
                return
            elif request_id in self.seen_ids:
                return
            else:
                self.pending = request
                self.seen_ids.add(request_id)
                result = None
        if result is not None:
            self.publisher.publish(result)

    def read_frames(self):
        while self.running:
            ok, frame = self.capture.read()
            stamp = time.time_ns()
            if not ok:
                self.failures += 1
                if self.failures >= 3:
                    self.reader_error = "Could not read a frame from USB camera"
                    self.running = False
                    return
                time.sleep(.1)
                continue
            self.failures = 0
            with self.lock:
                self.frame_id += 1
                self.latest = (self.frame_id, stamp, frame.copy())

    def poll(self):
        with self.lock:
            if self.pending is None or self.active_id is not None or self.latest is None:
                return
            request = self.pending
            frame_id, stamp, frame = self.latest
            if stamp <= request["requested_stamp_ns"]:
                return
            self.pending = None
            self.active_id = request["request_id"]
        self.worker = threading.Thread(target=self.infer,
                                       args=(request, frame_id, stamp, frame), daemon=True)
        self.worker.start()

    def infer(self, request, frame_id, stamp, frame):
        started = time.monotonic()
        result = {"request_id": request["request_id"], "source_id": self.source_id,
                  "capture_stamp_ns": stamp, "frame_id": frame_id, "valid": False}
        image = regions = None
        try:
            image = Image.fromarray(self.cv2.cvtColor(frame, self.cv2.COLOR_BGR2RGB))
            regions = self.detector.detect(image, self.max_new_tokens)
            result.update(estimate_pillars(regions, image.size, self.spacing, self.focal))
            if not result["valid"]:
                result["reason"] = "No valid pair of pillars"
        except Exception as exc:
            result["reason"] = str(exc)
        result["inference_time_s"] = time.monotonic() - started
        with self.lock:
            self.cache[request["request_id"]] = result
            if len(self.cache) > 32:
                self.cache.pop(next(iter(self.cache)))
            self.active_id = None
            self.completed += 1
        self.publisher.publish(result)
        if image is not None and regions is not None:
            try:
                self.output_dir.mkdir(parents=True, exist_ok=True)
                stem = "pillar_{:06d}_{}".format(frame_id, stamp)
                source_path = self.output_dir / (stem + "_input.png")
                image.save(source_path, format="PNG")
                saved = save_result(image, regions, self.detector.model_name,
                                    self.output_dir / (stem + "_result.png"),
                                    self.output_dir / (stem + ".json"), source_path,
                                    {key: result[key] for key in ("valid", "range_m", "offset_px", "offset_m") if key in result})
                print(json.dumps(saved, ensure_ascii=False), flush=True)
            except Exception as exc:
                print("Warning: could not save debug images: {}".format(exc), flush=True)

    def run(self):
        try:
            while self.running and (self.count == 0 or self.completed < self.count):
                self.publisher.rclpy.spin_once(self.publisher.node, timeout_sec=.05)
                self.poll()
            if self.reader_error:
                with self.lock:
                    pending = self.pending
                    self.pending = None
                if pending:
                    self.publisher.publish(dict(request_id=pending["request_id"],
                                                source_id=self.source_id, valid=False,
                                                reason=self.reader_error))
                raise RuntimeError(self.reader_error)
        finally:
            self.running = False
            self.reader.join(timeout=2.)
            if self.worker:
                self.worker.join()
            self.capture.release()


def camera_source(value):
    return int(value) if value.isdecimal() else value


def run(camera, output_dir, interval, count, detector, max_new_tokens,
        publisher=None, pillar_spacing=0.66, focal_length_px=700.0):
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("OpenCV is required to read a USB camera") from exc

    capture = cv2.VideoCapture(camera_source(camera))
    if not capture.isOpened():
        capture.release()
        raise RuntimeError("Could not open USB camera: {}".format(camera))
    saved = 0
    failures = 0
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        next_capture = time.monotonic()
        while count == 0 or saved < count:
            ok, frame = capture.read()
            if not ok:
                failures += 1
                if failures >= 3:
                    raise RuntimeError("Could not read a frame from USB camera")
                time.sleep(0.1)
                continue
            failures = 0
            now = time.monotonic()
            if now < next_capture:
                continue
            next_capture = now + interval
            image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
            stem = "pillar_{:06d}_{}".format(saved + 1, stamp)
            source_path = output_dir / (stem + "_input.png")
            result_path = output_dir / (stem + "_result.png")
            json_path = output_dir / (stem + ".json")
            regions = detector.detect(image, max_new_tokens)
            estimate = estimate_pillars(regions, image.size, pillar_spacing,
                                        focal_length_px)
            if publisher:
                publisher.publish(estimate)
            image.save(source_path, format="PNG")
            result = save_result(
                image, regions, detector.model_name, result_path, json_path,
                source_path, estimate
            )
            print(json.dumps(result, ensure_ascii=False), flush=True)
            saved += 1
    finally:
        capture.release()
    return saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", default="0", help="USB camera index or /dev/video path")
    parser.add_argument("-o", "--output-dir", type=Path,
                        default=Path("pillar_results"))
    parser.add_argument("--interval", type=float, default=2.0,
                        help="Minimum seconds between capture starts (default: 2)")
    parser.add_argument("--count", type=int, default=0,
                        help="Number of frames to process; 0 runs until Ctrl+C")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--ros", action="store_true", help="Publish estimates on ROS 2")
    parser.add_argument("--estimate-topic", default="/florence2/estimate")
    parser.add_argument("--capture-request-topic", default="/florence2/capture_request")
    parser.add_argument("--pillar-spacing", type=positive_finite, default=0.66)
    parser.add_argument("--focal-length-px", type=positive_finite, default=700.0)
    args = parser.parse_args()
    if not math.isfinite(args.interval) or args.interval <= 0:
        parser.error("--interval must be a positive finite number")
    if args.count < 0 or args.max_new_tokens < 1:
        parser.error("--count must be nonnegative and --max-new-tokens positive")
    if not args.estimate_topic.strip() or not args.capture_request_topic.strip():
        parser.error("Topic names must not be empty")
    publisher = None
    try:
        if args.ros:
            publisher = PillarEstimatePublisher(args.estimate_topic)
        detector = PillarDetector(args.model, args.device)
        if publisher:
            RequestDrivenCamera(args.camera, args.output_dir, detector,
                                args.max_new_tokens, publisher,
                                args.pillar_spacing, args.focal_length_px,
                                args.count, args.capture_request_topic).run()
        else:
            run(args.camera, args.output_dir, args.interval, args.count,
                detector, args.max_new_tokens, None,
                args.pillar_spacing, args.focal_length_px)
    except KeyboardInterrupt:
        print("Stopped.")
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        parser.exit(1, "Error: {}\n".format(exc))
    finally:
        if publisher:
            publisher.close()


if __name__ == "__main__":
    main()
