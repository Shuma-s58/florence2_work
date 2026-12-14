#!/usr/bin/env python3
"""Detect two pillars in one image with Florence-2 phrase grounding.

Example:
    python florence2_pillars_image.py photo.jpg --model ./Florence2-base-ms
"""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

from PIL import Image, ImageDraw, ImageOps

from florence2_phrase import TASK, load_font, make_regions

DEFAULT_MODEL = "microsoft/Florence-2-base"
PROMPT = "Two pillars."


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


def result_data(image, regions, model_name, input_image=None):
    result = {
        "task": TASK,
        "prompt": PROMPT,
        "model": model_name,
        "image_size": list(image.size),
        "candidate_count": len(regions),
        "recognized_two_pillars": len(regions) == 2,
        "regions": regions,
    }
    if input_image is not None:
        result["input_image"] = str(input_image)
    return result


def save_result(image, regions, model_name, output, json_path, input_image=None):
    output.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    annotate(image, regions).save(output, format="PNG")
    result = result_data(image, regions, model_name, input_image)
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
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    output = args.output or args.image.with_name(args.image.stem + "_pillars.png")
    json_path = args.json or output.with_suffix(".json")
    if output.suffix.lower() != ".png":
        parser.error("--output must be a PNG file")
    if len({args.image.resolve(), output.resolve(), json_path.resolve()}) != 3:
        parser.error("Input image, output PNG, and JSON must have different paths")
    try:
        with Image.open(args.image) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        detector = PillarDetector(args.model, args.device)
        regions = detector.detect(image, args.max_new_tokens)
        result = save_result(image, regions, args.model, output, json_path, args.image)
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        parser.exit(1, "Error: {}\n".format(exc))
    print(json.dumps(result, ensure_ascii=False))
    print("Saved: {} and {}".format(output.resolve(), json_path.resolve()))


if __name__ == "__main__":
    main()
