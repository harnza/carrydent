"""
Gradio demo: upload a panoramic X-ray, see flagged suspected caries.
Runs locally (python app/app.py) or as a free Hugging Face Space.
Put the trained weights at app/best.pt.
"""
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
from ultralytics import YOLO

WEIGHTS = Path(__file__).parent / "best.pt"
model = YOLO(str(WEIGHTS))
COLORS = {"caries": (255, 140, 0), "deep_caries": (220, 20, 60)}

DISCLAIMER = (
    "Educational research demo only. Not a medical device and not a diagnosis. "
    "Trained on a public dataset of panoramic X-rays (DENTEX, CC BY-NC-SA 4.0); "
    "it will miss lesions and flag things that are not caries."
)


def predict(image: np.ndarray, conf: float):
    if image is None:
        return None, "Upload an X-ray."
    r = model.predict(image, imgsz=1024, conf=conf, verbose=False)[0]
    out = image.copy()
    rows = []
    for b, s, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist()):
        name = model.names[int(c)]
        x0, y0, x1, y1 = map(int, b)
        color = COLORS.get(name, (255, 140, 0))
        cv2.rectangle(out, (x0, y0), (x1, y1), color, 3)
        cv2.putText(out, f"{name} {s:.2f}", (x0, max(15, y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        rows.append(f"- {name}: confidence {s:.2f}")
    summary = f"**{len(rows)} suspected lesion(s)** at threshold {conf:.2f}\n" + "\n".join(rows)
    return out, summary


with gr.Blocks(title="Carry: caries detection on dental X-rays") as demo:
    gr.Markdown("# Carry: caries detection and watch-or-drill triage")
    gr.Markdown(DISCLAIMER)
    with gr.Row():
        with gr.Column():
            inp = gr.Image(type="numpy", label="Panoramic X-ray")
            conf = gr.Slider(0.05, 0.9, value=0.25, step=0.05, label="Confidence threshold (lower = more sensitive)")
            btn = gr.Button("Detect")
        with gr.Column():
            out_img = gr.Image(label="Model output")
            out_txt = gr.Markdown()
    btn.click(predict, [inp, conf], [out_img, out_txt])

if __name__ == "__main__":
    demo.launch()
