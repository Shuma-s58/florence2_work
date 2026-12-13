#!/usr/bin/env python3
"""Read a USB camera every two seconds and detect two pillars.

Example:
    python florence2_pillars_camera.py --camera 0 --model ./Florence2-base-ms
Press Ctrl+C to stop. The model is loaded once and reused for every frame.
"""

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

from florence2_pillars_image import DEFAULT_MODEL, PillarDetector, save_result


def camera_source(value):
    return int(value) if value.isdecimal() else value


def run(camera, output_dir, interval, count, detector, max_new_tokens):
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
            image.save(source_path, format="PNG")
            regions = detector.detect(image, max_new_tokens)
            result = save_result(
                image, regions, detector.model_name, result_path, json_path, source_path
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
    args = parser.parse_args()
    if not 0 < args.interval < float("inf"):
        parser.error("--interval must be a positive finite number")
    if args.count < 0 or args.max_new_tokens < 1:
        parser.error("--count must be nonnegative and --max-new-tokens positive")
    try:
        detector = PillarDetector(args.model, args.device)
        run(args.camera, args.output_dir, args.interval, args.count,
            detector, args.max_new_tokens)
    except KeyboardInterrupt:
        print("Stopped.")
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        parser.exit(1, "Error: {}\n".format(exc))


if __name__ == "__main__":
    main()
