#!/usr/bin/env python3
"""Read a USB camera every two seconds and detect two pillars.

Example:
    python florence2_pillars_camera.py --camera 0 --model ./Florence2-base-ms
Press Ctrl+C to stop. The model is loaded once and reused for every frame.
"""

import argparse
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

from florence2_pillars_image import (DEFAULT_MODEL, PillarDetector,
                                    PillarEstimatePublisher, estimate_pillars,
                                    positive_finite, save_result)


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
    parser.add_argument("--pillar-spacing", type=positive_finite, default=0.66)
    parser.add_argument("--focal-length-px", type=positive_finite, default=700.0)
    args = parser.parse_args()
    if not math.isfinite(args.interval) or args.interval <= 0:
        parser.error("--interval must be a positive finite number")
    if args.count < 0 or args.max_new_tokens < 1:
        parser.error("--count must be nonnegative and --max-new-tokens positive")
    if not args.estimate_topic.strip():
        parser.error("--estimate-topic must not be empty")
    publisher = None
    try:
        if args.ros:
            publisher = PillarEstimatePublisher(args.estimate_topic)
        detector = PillarDetector(args.model, args.device)
        run(args.camera, args.output_dir, args.interval, args.count,
            detector, args.max_new_tokens, publisher,
            args.pillar_spacing, args.focal_length_px)
    except KeyboardInterrupt:
        print("Stopped.")
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        if publisher:
            publisher.publish({"valid": False})
        parser.exit(1, "Error: {}\n".format(exc))
    finally:
        if publisher:
            publisher.close()


if __name__ == "__main__":
    main()
