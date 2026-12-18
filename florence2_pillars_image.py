#!/usr/bin/env python3
"""Detect two pillars from an image using native Transformers Florence-2.

Target: Ubuntu 20.04 (x86_64), Python 3.10, torch 2.6.0+cu126,
transformers 4.57.1, NVIDIA RTX 3050 6GB Laptop GPU.

Examples:
    python florence2_pillars_image.py photo.jpg --device cuda
    python florence2_pillars_image.py photo.jpg --device cuda --model microsoft/Florence-2-base
"""

import argparse
import json
import math
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

TASK = "<CAPTION_TO_PHRASE_GROUNDING>"
PROMPT = "color ball."
#PROMPT = "Purple pillar."
DEFAULT_MODEL = "microsoft/Florence-2-base"


def positive_finite(value):
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        raise argparse.ArgumentTypeError("must be a positive finite number")
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be a positive finite number")
    return number


def load_font(path=None, size=20):
    if path:
        return ImageFont.truetype(str(path), size)
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    ):
        if Path(candidate).is_file():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default()


def make_regions(result, image_size):
    """Same bbox normalization and output shape as florence2_phrase.py."""
    if not isinstance(result, dict) or "bboxes" not in result or "labels" not in result:
        raise ValueError("Grounding result must contain bboxes and labels")
    labels, boxes = result["labels"], result["bboxes"]
    if len(labels) != len(boxes):
        raise ValueError("Grounding labels and bboxes have different lengths")
    width, height = image_size
    regions = []
    for index, (label, box) in enumerate(zip(labels, boxes), 1):
        coordinates = [float(value) for value in box]
        if len(coordinates) != 4 or not all(map(math.isfinite, coordinates)):
            raise ValueError("Invalid bbox for region {}: {}".format(index, box))
        x1, y1, x2, y2 = coordinates
        if x2 <= x1 or y2 <= y1:
            raise ValueError("Invalid bbox ordering for region {}: {}".format(index, box))
        clipped = [max(0.0, min(x1, width)), max(0.0, min(y1, height)),
                   max(0.0, min(x2, width)), max(0.0, min(y2, height))]
        if clipped[2] <= clipped[0] or clipped[3] <= clipped[1]:
            raise ValueError("Bbox outside input image for region {}: {}".format(index, box))
        regions.append({"id": index, "label": str(label), "bbox": clipped})
    return regions


def estimate_pillars(regions, image_size, pillar_spacing=0.66,
                     focal_length_px=700.0):
    """Preserve original two-pillar range/offset interface and geometry."""
    invalid = {"valid": False}
    try:
        width, height = map(float, image_size)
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
    """ROS 2 publisher; only imported if --ros is requested."""

    def __init__(self, topic="/florence2/estimate"):
        try:
            import rclpy
            from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, HistoryPolicy
            from std_msgs.msg import String
        except ImportError as exc:
            raise RuntimeError(
                "ROS 2 rclpy is unavailable in this Python 3.10 environment. "
                "Ubuntu 20.04/Foxy usually provides rclpy for Python 3.8. "
                "Run without --ros, or use a separate ROS 2 bridge. Details: {}".format(exc)
            ) from exc
        self.rclpy, self.String = rclpy, String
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

    def close(self):
        self.node.destroy_node()
        if self.owns_context and self.rclpy.ok():
            self.rclpy.shutdown()


class PillarDetector:
    """Load native Florence2ForConditionalGeneration once and reuse it."""

    def __init__(self, model_name=DEFAULT_MODEL, requested_device="auto", requested_dtype="auto"):
        try:
            import torch
            from transformers import AutoProcessor, Florence2ForConditionalGeneration
        except ImportError as exc:
            raise RuntimeError(
                "Install PyTorch 2.6.0+cu126 and transformers==4.57.1 "
                "in the active Python 3.10 virtualenv: {}".format(exc)
            ) from exc
        device = requested_device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Use --device cpu.")
        if requested_dtype not in ("auto", "float16", "float32"):
            raise ValueError("requested_dtype must be auto, float16, or float32")
        if requested_dtype == "auto":
            requested_dtype = "float16" if device == "cuda" else "float32"
        if device == "cpu" and requested_dtype == "float16":
            raise ValueError("Use float32 on CPU")
        dtype = torch.float16 if requested_dtype == "float16" else torch.float32

        # Transformers 4.57.x includes Florence-2 natively. The Xavier-specific
        # trust_remote_code/flash_attn patches are deliberately not used here.
        print("Loading Florence-2: model={}, device={}, dtype={}".format(
            model_name, device, requested_dtype), flush=True)
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = Florence2ForConditionalGeneration.from_pretrained(
            model_name, torch_dtype=dtype
        ).to(device).eval()
        self.torch, self.device, self.dtype = torch, device, dtype
        self.model_name = model_name

    def detect(self, image, max_new_tokens=256, prompt=PROMPT):
        inputs = self.processor(text=TASK + prompt, images=image, return_tensors="pt")
        inputs = {
            key: value.to(device=self.device, dtype=self.dtype)
            if value.is_floating_point() else value.to(device=self.device)
            for key, value in inputs.items()
        }
        with self.torch.inference_mode():
            ids = self.model.generate(
                **inputs, max_new_tokens=max_new_tokens,
                num_beams=3, do_sample=False
            )
        raw = self.processor.batch_decode(ids, skip_special_tokens=False)[0]
        parsed = self.processor.post_process_generation(raw, task=TASK, image_size=image.size)
        if TASK not in parsed:
            raise RuntimeError("The model output did not contain a grounding result")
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
        width, height = bounds[2] - bounds[0] + 8, bounds[3] - bounds[1] + 6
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
        "task": TASK, "prompt": PROMPT, "model": model_name,
        "image_size": list(image.size), "candidate_count": len(regions),
        "recognized_two_pillars": len(regions) == 2,
        "regions": regions, "estimate": estimate,
    }
    if input_image is not None:
        result["input_image"] = str(input_image)
    return result


def save_result(image, regions, model_name, output, json_path,
                input_image=None, estimate=None):
    output.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    annotate(image, regions).save(output, format="PNG")
    result = result_data(image, regions, model_name, input_image, estimate)
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Input image")
    parser.add_argument("-o", "--output", type=Path, help="Annotated PNG")
    parser.add_argument("--json", type=Path, help="Result JSON")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--dtype", choices=("auto", "float16", "float32"), default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--ros", action="store_true", help="Publish estimates via ROS 2 (requires Python 3.10 rclpy)")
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
        detector = PillarDetector(args.model, args.device, args.dtype)
        regions = detector.detect(image, args.max_new_tokens)
        estimate = estimate_pillars(regions, image.size, args.pillar_spacing, args.focal_length_px)
        if publisher:
            if not publisher.wait_for_subscriber():
                print("Warning: no ROS 2 subscriber discovered within 5 seconds")
            publisher.publish(estimate)
            publisher.rclpy.spin_once(publisher.node, timeout_sec=0.2)
        result = save_result(image, regions, args.model, output, json_path, args.image, estimate)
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
