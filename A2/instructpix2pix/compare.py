"""Evaluate one pipeline on a fixed held-out split with paired reference proxies."""
import argparse
import csv
import json
import time
from pathlib import Path


CLIP_ID = "openai/clip-vit-base-patch32"
METRICS = ["clip_target_similarity", "clip_input_similarity", "clip_direction_similarity", "paired_mae", "seconds"]


def clip_scores(pred, target, source, eps=1e-6):
    """Three CLIP image-embedding scores (1-D tensors in, floats out).

    target similarity    cos(E(pred), E(target))                  closeness to the one reference edit
    input similarity     cos(E(pred), E(source))                  how much of the input is kept (paper Fig. 8, y-axis)
    direction similarity cos(E(pred)-E(source), E(target)-E(source))
        Paper Fig. 8 uses a caption-to-caption text direction; this dataset has no captions, so the reference
        edit's image direction stands in for it. NaN when the prediction or the target barely moves.
    """
    import torch
    cos = torch.nn.functional.cosine_similarity
    target_sim = cos(pred, target, dim=0).item()
    input_sim = cos(pred, source, dim=0).item()
    d_pred, d_ref = pred - source, target - source
    if d_pred.norm() < eps or d_ref.norm() < eps:
        direction = float("nan")
    else:
        direction = cos(d_pred, d_ref, dim=0).item()
    return target_sim, input_sim, direction


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--model", default="timbrooks/instruct-pix2pix")
    parser.add_argument("--unet", help="Run directory or checkpoint-N containing the fine-tuned unet")
    parser.add_argument("--output", required=True)
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--text_guidance", type=float, default=7.5)
    parser.add_argument("--image_guidance", type=float, default=1.5)
    return parser


def parse_args(argv=None):
    """argv: list kiểu CLI, ví dụ ["--data", "...", "--output", "..."] (dùng được trong notebook)."""
    import math
    parser = build_parser()
    args = parser.parse_args(argv)
    if not all(math.isfinite(x) and x >= 1 for x in (args.text_guidance,args.image_guidance)):
        parser.error("guidance values must be finite and >= 1")
    if args.limit < 1 or args.steps < 1 or args.resolution < 64 or args.resolution % 8:
        parser.error("Positive limit/steps and resolution divisible by 8 (>=64) required")
    return args


def load_models(model="timbrooks/instruct-pix2pix", unet=None):
    """Nạp pipeline + CLIP một lần; truyền lại vào evaluate() cho nhiều cấu hình guidance."""
    import torch
    from diffusers import StableDiffusionInstructPix2PixPipeline, UNet2DConditionModel
    from transformers import CLIPModel, CLIPProcessor
    if not torch.cuda.is_available():
        raise RuntimeError("Run comparison on a CUDA GPU")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    pipe = StableDiffusionInstructPix2PixPipeline.from_pretrained(model, torch_dtype=dtype)
    if unet:
        pipe.unet = UNet2DConditionModel.from_pretrained(unet, subfolder="unet", torch_dtype=dtype)
    pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    clip = CLIPModel.from_pretrained(CLIP_ID).to("cuda").eval()
    processor = CLIPProcessor.from_pretrained(CLIP_ID)
    return pipe, clip, processor


def evaluate(args, models=None, dataset=None, verbose=True):
    """Chạy đánh giá. models=(pipe, clip, processor) từ load_models để tái sử dụng."""
    import numpy as np
    import torch
    from PIL import Image, ImageOps
    from datasets import load_from_disk
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Use a new output directory to preserve comparisons: {output}")
    if models is None:
        models = load_models(args.model, args.unet)
    pipe, clip, processor = models
    output.mkdir(parents=True, exist_ok=True)
    if dataset is None:
        dataset = load_from_disk(args.data)[args.split]
    rows = []
    with torch.inference_mode():
        for i in range(min(args.limit, len(dataset))):
            row = dataset[i]
            source = ImageOps.fit(row["input_image"].convert("RGB"), (args.resolution, args.resolution))
            target = ImageOps.fit(row["edited_image"].convert("RGB"), source.size)
            torch.cuda.synchronize()
            start = time.perf_counter()
            result = pipe(row["edit_prompt"], image=source, num_inference_steps=args.steps,
                          guidance_scale=args.text_guidance, image_guidance_scale=args.image_guidance,
                          generator=torch.Generator("cuda").manual_seed(args.seed+i))
            torch.cuda.synchronize()
            seconds = time.perf_counter()-start
            prediction = result.images[0]
            flagged = bool(result.nsfw_content_detected[0]) if result.nsfw_content_detected is not None else False
            pixels = processor(images=[prediction, target, source], return_tensors="pt").to("cuda")
            pred_f, target_f, source_f = clip.get_image_features(**pixels).float()
            similarity, input_sim, direction = clip_scores(pred_f, target_f, source_f)
            mae = float(np.abs(np.asarray(prediction, dtype=np.float32)-np.asarray(target, dtype=np.float32)).mean()/255)
            panel = Image.new("RGB", (3*args.resolution, args.resolution))
            for col, image in enumerate([source, target, prediction]):
                panel.paste(image, (col*args.resolution, 0))
            panel.save(output/f"{i:04d}_input_target_prediction.png")
            prediction.save(output/f"{i:04d}_prediction.png")
            rows.append(dict(index=i, prompt=row["edit_prompt"], clip_target_similarity=similarity,
                             clip_input_similarity=input_sim, clip_direction_similarity=direction,
                             paired_mae=mae, seconds=seconds, safety_flagged=flagged))
    with (output/"metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    summary = dict(config=vars(args), count=len(rows), safety_flagged=sum(r["safety_flagged"] for r in rows),
                   note="Reference similarity proxies; not instruction-following accuracy. Pretrained training overlap is possible.")
    for key in METRICS:
        values = [r[key] for r in rows if r[key] == r[key]]  # bỏ NaN (direction khi ảnh gần như không đổi)
        summary[f"mean_{key}"] = sum(values)/len(values) if values else float("nan")
    (output/"summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if verbose:
        print(json.dumps(summary, indent=2))
    return summary


def main(argv=None):
    return evaluate(parse_args(argv))


if __name__ == "__main__":
    main()
