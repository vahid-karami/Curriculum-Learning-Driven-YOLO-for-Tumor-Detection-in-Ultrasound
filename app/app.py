"""Gradio demo: breast tumour detection in ultrasound with a curriculum-trained YOLOv5 (ONNX).

Runs on CPU with onnxruntime only (no PyTorch needed), so it fits a free Hugging Face Space.
Put the exported model next to this file as `best.onnx` (see notebook Step 13).
"""
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import onnxruntime as ort

HERE = Path(__file__).parent
MODEL_PATH = HERE / "best.onnx"
CLASS_NAMES = ["Benign", "Malignant"]
IMG_SIZE = 640

sess = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
INPUT_NAME = sess.get_inputs()[0].name


def letterbox(img, size=IMG_SIZE, pad_value=114):
    """Resize the longest side to `size`, keep the aspect ratio, pad the rest with grey."""
    h, w = img.shape[:2]
    s = size / max(h, w)
    nw, nh = int(w * s), int(h * s)
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    out = np.full((size, size, 3), pad_value, dtype=np.uint8)
    px, py = (size - nw) // 2, (size - nh) // 2
    out[py:py + nh, px:px + nw] = resized
    return out, s, px, py


def detect(image, conf_thres=0.25, iou_thres=0.45):
    if image is None:
        return None, "Upload an image."
    rgb = image if image.ndim == 3 else np.repeat(image[..., None], 3, 2)
    rgb = rgb[..., :3]
    lb, s, px, py = letterbox(rgb)
    x = lb.transpose(2, 0, 1)[None].astype(np.float32) / 255.0

    # YOLOv5 output: (1, N, 5 + nc) = cx, cy, w, h, objectness, class scores (in 640x640 pixels)
    pred = sess.run(None, {INPUT_NAME: x})[0][0]
    cls = pred[:, 5:].argmax(1)
    score = pred[:, 4] * pred[np.arange(len(pred)), 5 + cls]
    keep = score > conf_thres
    pred, cls, score = pred[keep], cls[keep], score[keep]
    if len(pred):
        # undo the letterbox: back to the original image's pixels, as x, y, w, h
        boxes = np.stack([(pred[:, 0] - pred[:, 2] / 2 - px) / s,
                          (pred[:, 1] - pred[:, 3] / 2 - py) / s,
                          pred[:, 2] / s, pred[:, 3] / s], 1)
    else:
        boxes = np.zeros((0, 4))
    idx = cv2.dnn.NMSBoxes(boxes.tolist(), score.tolist(), conf_thres, iou_thres)

    out, lines = rgb.copy(), []
    for i in np.array(idx).flatten():
        x1, y1, w, h = boxes[i].astype(int)
        x1, y1 = max(0, x1), max(0, y1)          # keep boxes inside the image
        color = (255, 0, 0) if cls[i] else (255, 165, 0)
        cv2.rectangle(out, (x1, y1), (x1 + w, y1 + h), color, 2)
        cv2.putText(out, f"{CLASS_NAMES[cls[i]]} {score[i]:.2f}", (x1, max(15, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        lines.append(f"{CLASS_NAMES[cls[i]]}: confidence {score[i]:.2f}, box ({x1}, {y1}, {w}x{h})")
    return out, "\n".join(lines) or "No tumour detected."


examples = [[str(p), 0.25, 0.45] for p in sorted((HERE / "examples").glob("*.png"))]

demo = gr.Interface(
    fn=detect,
    inputs=[gr.Image(type="numpy", label="Breast ultrasound (B-mode)"),
            gr.Slider(0.05, 0.95, 0.25, label="Confidence threshold"),
            gr.Slider(0.1, 0.9, 0.45, label="NMS IoU threshold")],
    outputs=[gr.Image(label="Detections"), gr.Textbox(label="Result")],
    title="Curriculum YOLO: breast tumour detection in ultrasound",
    description=("Research demo, not for clinical use. Reproduction of Park et al., "
                 "'Curriculum Learning-Driven YOLO for Tumor Detection in Ultrasound Using "
                 "Hierarchically Zoomed-In Images', Appl. Sci. 2025. Trained on OASBUD (CC BY-NC 4.0)."),
    examples=examples or None,
)

if __name__ == "__main__":
    demo.launch()
