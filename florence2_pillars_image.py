#!/usr/bin/env python3
"""Detect two pillars in one image with Florence-2 phrase grounding.

Example:
    python florence2_pillars_image.py photo.jpg --model ./Florence2-base-ms
"""

import argparse
import json
import math
import time
from pathlib import Path
from unittest.mock import patch

from PIL import Image, ImageDraw, ImageOps

from florence2_phrase import TASK, load_font, make_regions

DEFAULT_MODEL = "microsoft/Florence-2-base"
PROMPT = "Two pillars."


def positive_finite(value):
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        raise argparse.ArgumentTypeError("must be a positive finite number")
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be a positive finite number")
    return number


def estimate_pillars(regions, image_size, pillar_spacing=0.66,
                     focal_length_px=700.0):
    """Estimate range and optical-right offset from two separate visible boxes.

    Overlap of the two boxes in both axes is treated as a duplicate detection.
    """
    invalid = {"valid": False}
    try:
        width, height = image_size
        width, height = float(width), float(height)
        spacing, focal = float(pillar_spacing), float(focal_length_px)
        if not all(math.isfinite(v) and v > 0 for v in
                   (width, height, spacing, focal)) or len(regions) != 2:
            return invalid
        boxes = []
        for region in regions:
            box = region["bbox"]
            if len(box) != 4:
                return invalid
            x1, y1, x2, y2 = (float(v) for v in box)
            if not all(map(math.isfinite, (x1, y1, x2, y2))):
                return invalid
            if not (0 < x1 < x2 < width and 0 <= y1 < y2 <= height):
                return invalid
            boxes.append((x1, y1, x2, y2))
        a, b = boxes
        if min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1]):
            return invalid
        u1, u2 = (a[0] + a[2]) / 2.0, (b[0] + b[2]) / 2.0
        distance = abs(u2 - u1)
        if distance < 5:
            return invalid
        offset_px = (u1 + u2) / 2.0 - width / 2.0
        range_m = focal * spacing / distance
        offset_m = offset_px * range_m / focal
        if not all(map(math.isfinite, (offset_px, range_m, offset_m))) or range_m <= 0:
            return invalid
        return {"valid": True, "range_m": range_m,
                "offset_px": offset_px, "offset_m": offset_m}
    except (TypeError, ValueError, KeyError, IndexError, OverflowError, ZeroDivisionError):
        return invalid


class PillarEstimatePublisher:
    """One ROS node per process; imports ROS only when explicitly constructed."""

    def __init__(self, topic="/florence2/estimate"):
        try:
            import rclpy
            from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
            from std_msgs.msg import String
        except ImportError as exc:
            raise RuntimeError("ROS 2 import failed in this Python environment: {}".format(exc)) from exc
        self.rclpy = rclpy
        self.String = String
        self.owns_context = not rclpy.ok()
        if self.owns_context:
            rclpy.init()
        try:
            self.node = rclpy.create_node("florence2_pillar_estimator")
            qos = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=10,
                             reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.VOLATILE)
            self.publisher = self.node.create_publisher(String, topic, qos)
        except Exception:
            if self.owns_context:
                rclpy.shutdown()
            raise

    def wait_for_subscriber(self, timeout=5.0):
        deadline = time.monotonic() + timeout
        while self.publisher.get_subscription_count() == 0 and time.monotonic() < deadline:
            self.rclpy.spin_once(self.node, timeout_sec=min(0.1, max(0, deadline - time.monotonic())))
        return self.publisher.get_subscription_count() > 0

    def publish(self, estimate):
        message = self.String()
        message.data = json.dumps(estimate, allow_nan=False)
        self.publisher.publish(message)
        self.rclpy.spin_once(self.node, timeout_sec=0)

    def close(self):
        self.node.destroy_node()
        if self.owns_context and self.rclpy.ok():
            self.rclpy.shutdown()


class PillarDetector:
    """Keep the model in memory across camera frames."""

    def __init__(self, model_name, requested_device):
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoProcessor
            from transformers.dynamic_module_utils import get_imports
        except ImportError as exc:
            raise RuntimeError(
                "Install the dependencies described in README_xavior.md"
            ) from exc

        device = requested_device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Use --device cpu.")
        #dtype = torch.float16 if device == "cuda" else torch.float32
        dtype = torch.float32

        def fixed_get_imports(filename):
            return [name for name in get_imports(filename) if name != "flash_attn"]

        with patch("transformers.dynamic_module_utils.get_imports", fixed_get_imports):
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                trust_remote_code=True,
                torch_dtype=dtype,
                attn_implementation="eager",
            ).to(device).eval()
        self.processor = AutoProcessor.from_pretrained(
            model_name, trust_remote_code=True
        )
        self.model = model
        self.torch = torch
        self.device = device
        self.dtype = dtype
        self.model_name = model_name

    def detect(self, image, max_new_tokens=512):
        inputs = self.processor(
            text=TASK + PROMPT, images=image, return_tensors="pt"
        )
        inputs = {
            key: value.to(device=self.device, dtype=self.dtype)
            if value.is_floating_point() else value.to(device=self.device)
            for key, value in inputs.items()
        }
        with self.torch.inference_mode():
            ids = self.model.generate(
                input_ids=inputs["input_ids"], pixel_values=inputs["pixel_values"],  max_new_tokens=max_new_tokens,
                num_beams=3, do_sample=False, synced_gpus=False,
            )
        raw = self.processor.batch_decode(ids, skip_special_tokens=False)[0]
        parsed = self.processor.post_process_generation(
            raw, task=TASK, image_size=image.size
        )
        if TASK not in parsed:
            raise RuntimeError("The model output did not contain a grounding result.")
        return make_regions(parsed[TASK], image.size)


def annotate(image, regions):
    output = image.copy()
    draw = ImageDraw.Draw(output)
    font = load_font(None, 20)
    for region in regions:
        box = region["bbox"]
        draw.rectangle(box, outline="red", width=3)
        label = "pillar {}".format(region["id"])
        bounds = draw.textbbox((0, 0), label, font=font)
        width = bounds[2] - bounds[0] + 8
        height = bounds[3] - bounds[1] + 6
        x = max(0, min(int(box[0]), image.width - width))
        y = max(0, min(int(box[1]) - height, image.height - height))
        draw.rectangle((x, y, x + width, y + height), fill="red")
        draw.text((x + 4 - bounds[0], y + 3 - bounds[1]),
                  label, font=font, fill="white")
    return output


def result_data(image, regions, model_name, input_image=None, estimate=None):
    if estimate is None:
        estimate = estimate_pillars(regions, image.size)
    result = {
        "task": TASK,
        "prompt": PROMPT,
        "model": model_name,
        "image_size": list(image.size),
        "candidate_count": len(regions),
        "recognized_two_pillars": len(regions) == 2,
        "regions": regions,
        "estimate": estimate,
    }
    if input_image is not None:
        result["input_image"] = str(input_image)
    return result


def save_result(image, regions, model_name, output, json_path, input_image=None,
                estimate=None):
    output.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    annotate(image, regions).save(output, format="PNG")
    result = result_data(image, regions, model_name, input_image, estimate)
    json_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Input image")
    parser.add_argument("-o", "--output", type=Path, help="Annotated PNG")
    parser.add_argument("--json", type=Path, help="Result JSON")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--ros", action="store_true", help="Publish estimates on ROS 2")
    parser.add_argument("--estimate-topic", default="/florence2/estimate")
    parser.add_argument("--pillar-spacing", type=positive_finite, default=0.66)
    parser.add_argument("--focal-length-px", type=positive_finite, default=700.0)
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    output = args.output or args.image.with_name(args.image.stem + "_pillars.png")
    json_path = args.json or output.with_suffix(".json")
    if output.suffix.lower() != ".png":
        parser.error("--output must be a PNG file")
    if len({args.image.resolve(), output.resolve(), json_path.resolve()}) != 3:
        parser.error("Input image, output PNG, and JSON must have different paths")
    if not args.estimate_topic.strip():
        parser.error("--estimate-topic must not be empty")
    publisher = None
    try:
        if args.ros:
            publisher = PillarEstimatePublisher(args.estimate_topic)
        with Image.open(args.image) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        detector = PillarDetector(args.model, args.device)
        regions = detector.detect(image, args.max_new_tokens)
        estimate = estimate_pillars(regions, image.size, args.pillar_spacing,
                                    args.focal_length_px)
        if publisher:
            if not publisher.wait_for_subscriber():
                print("Warning: no ROS 2 subscriber discovered within 5 seconds.")
            publisher.publish(estimate)
            publisher.rclpy.spin_once(publisher.node, timeout_sec=0.2)
        result = save_result(image, regions, args.model, output, json_path,
                             args.image, estimate)
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        if publisher:
            publisher.publish({"valid": False})
        parser.exit(1, "Error: {}\n".format(exc))
    finally:
        if publisher:
            publisher.close()
    print(json.dumps(result, ensure_ascii=False))
    print("Saved: {} and {}".format(output.resolve(), json_path.resolve()))


if __name__ == "__main__":
    main()
