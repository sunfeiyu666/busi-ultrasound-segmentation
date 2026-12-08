"""Serve the BUSI classroom demo on the local machine."""

import argparse
import os
from functools import lru_cache

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
import gradio as gr

from .closeout import EXPERIMENTS, SUPPLEMENTS
from .experiment import COMMON, DATA, LABELS, load_checkpoint, otsu_mask
from .train import THRESHOLD, overlay_mask, prepare_image


SAMPLE_MODE = "BUSI 验证样本"
UPLOAD_MODE = "上传图像"
SIZE = COMMON["image_size"]
VALIDATION_IMAGES = DATA / "val" / "images"
VALIDATION_MASKS = DATA / "val" / "masks"


@lru_cache(maxsize=5)
def get_model(experiment):
    item = EXPERIMENTS[experiment]
    return load_checkpoint(item.model, item.folder)


def available_methods():
    return {
        **LABELS,
        **{key: SUPPLEMENTS[key].label for key in ("E5", "E6")
           if (SUPPLEMENTS[key].folder / "best_unet.pt").is_file()},
    }


@torch.inference_mode()
def infer(experiment, image):
    preprocess = "raw" if experiment == "E1" else EXPERIMENTS[experiment].preprocess
    pixels = prepare_image(image, SIZE, preprocess)
    if experiment == "E1":
        return otsu_mask(np.rint(pixels * 255).astype(np.uint8))
    tensor = torch.from_numpy(pixels)[None, None, ...]
    return (get_model(experiment)(tensor).sigmoid()[0, 0] >= THRESHOLD).numpy()


def render(mode, sample, uploaded, experiment):
    methods = available_methods()
    if experiment not in methods:
        raise gr.Error("请选择分割方法。")
    if mode == SAMPLE_MODE:
        if sample not in sample_names():
            raise gr.Error("请选择一张 BUSI 验证图像。")
        with Image.open(VALIDATION_IMAGES / sample) as image:
            original = image.copy()
        with Image.open(VALIDATION_MASKS / sample) as mask:
            truth = np.asarray(mask.convert("L").resize((SIZE, SIZE), Image.Resampling.NEAREST)) > 0
    else:
        if uploaded is None:
            raise gr.Error("请上传一张超声图像。")
        original = ImageOps.exif_transpose(uploaded)
        truth = None

    gray = np.rint(prepare_image(original, SIZE) * 255).astype(np.uint8)
    predicted = infer(experiment, original)
    annotations = None if truth is None else overlay_mask(gray, truth, (56, 217, 135))
    prediction = overlay_mask(gray, predicted, (255, 95, 85))
    info = f"**{methods[experiment]}** · 预测前景占比 {predicted.mean():.1%}"
    if truth is not None:
        if truth.any():
            intersection = int((predicted & truth).sum())
            dice = 2 * intersection / (predicted.sum() + truth.sum())
            iou = intersection / (predicted | truth).sum()
            info += f" · Dice **{dice:.3f}** · IoU **{iou:.3f}**"
        else:
            info += " · 正常样本，出现误报" if predicted.any() else " · 正常样本，预测为空"
    return Image.fromarray(gray), annotations, prediction, info


def sample_names():
    return sorted(path.name for path in VALIDATION_IMAGES.glob("*.png"))


def build_demo():
    samples = sample_names()
    with gr.Blocks(title="乳腺超声病灶分割", theme=gr.themes.Soft(primary_hue="teal")) as demo:
        gr.Markdown("# 乳腺超声病灶分割\n选择一张 BUSI 验证图像或上传超声图，比较不同方法的分割结果。仅用于课程研究演示。")
        with gr.Row():
            mode = gr.Radio([SAMPLE_MODE, UPLOAD_MODE], value=SAMPLE_MODE, label="图像来源")
            method = gr.Dropdown([(f"{key} · {label}", key) for key, label in available_methods().items()],
                                 value="E2", label="分割方法")
        with gr.Row():
            sample = gr.Dropdown(samples, value=samples[0] if samples else None, label="BUSI 验证样本")
            uploaded = gr.Image(type="pil", sources=["upload"], label="上传 PNG 或 JPEG", height=180)
        run = gr.Button("运行分割", variant="primary")
        metrics = gr.Markdown()
        with gr.Row():
            raw = gr.Image(label="超声原图（模型输入尺寸）", interactive=False, format="png")
            target = gr.Image(label="人工标注（绿色）", interactive=False, format="png")
            prediction = gr.Image(label="预测区域（红色）", interactive=False, format="png")
        run.click(render, [mode, sample, uploaded, method], [raw, target, prediction, metrics], api_name="segment")
    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    build_demo().launch(server_name="127.0.0.1", server_port=args.port, share=False, show_error=True)
