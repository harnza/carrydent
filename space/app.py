"""
Carry demo for Hugging Face Spaces.
Upload a panoramic dental X-ray (or pick an example) and see suspected caries,
sorted into Watch (shallow caries) and Drill (deep caries).
"""
from pathlib import Path

import cv2
import gradio as gr
from ultralytics import YOLO

HERE = Path(__file__).parent
model = YOLO(str(HERE / "best.pt"))

# RGB colors (Gradio gives RGB arrays)
LABELS = {
    "caries": ("Watch", "shallow caries", (255, 165, 0)),
    "deep_caries": ("Drill", "deep caries", (220, 20, 60)),
}

DISCLAIMER = (
    "**Educational research demo. Not a medical device and not a diagnosis.** "
    "Trained on the public DENTEX dataset of panoramic X-rays (CC BY-NC-SA 4.0). "
    "On held-out test X-rays it found about 61% of lesions and raised about 1.8 false alarms per X-ray, "
    "so it will miss caries and flag things that are not caries. "
    "Watch / Drill is a research triage idea, not a treatment recommendation."
)


def predict(image, conf):
    if image is None:
        return None, "Upload a panoramic X-ray or click an example below."
    r = model.predict(image, imgsz=1024, conf=conf, verbose=False)[0]
    out = image.copy()
    h, w = out.shape[:2]
    thick = max(2, w // 500)
    scale = max(0.6, w / 2000)
    counts = {"caries": 0, "deep_caries": 0}
    rows = []
    for b, s, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist()):
        name = model.names[int(c)]
        tag, desc, color = LABELS.get(name, (name, name, (255, 165, 0)))
        counts[name] = counts.get(name, 0) + 1
        x0, y0, x1, y1 = map(int, b)
        cv2.rectangle(out, (x0, y0), (x1, y1), color, thick)
        cv2.putText(out, f"{tag} {s:.2f}", (x0, max(20, y0 - 8)), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick)
        rows.append(f"- **{tag}**: {desc}, confidence {s:.2f}")
    summary = (
        f"### {counts['caries']} Watch, {counts['deep_caries']} Drill\n"
        f"Confidence threshold {conf:.2f}. Lower it to catch more lesions (and more false alarms).\n\n"
        + ("\n".join(rows) if rows else "No suspected lesions at this threshold.")
    )
    return out, summary


examples = [[str(p), 0.25] for p in sorted((HERE / "examples").glob("*.png"))]

with gr.Blocks(title="Carry: caries detection and watch-or-drill triage") as demo:
    gr.Markdown("# Carry\n### Caries detection and watch-or-drill triage on panoramic dental X-rays")
    gr.Markdown(DISCLAIMER)
    with gr.Row():
        with gr.Column():
            inp = gr.Image(type="numpy", label="Panoramic X-ray")
            conf = gr.Slider(0.05, 0.9, value=0.25, step=0.05, label="Confidence threshold")
            btn = gr.Button("Detect", variant="primary")
        with gr.Column():
            out_img = gr.Image(label="Orange = Watch (shallow caries), Red = Drill (deep caries)")
            out_txt = gr.Markdown()
    if examples:
        gr.Examples(examples, [inp, conf], label="Example X-rays from the held-out test set")
    btn.click(predict, [inp, conf], [out_img, out_txt])
    gr.Markdown("Code and full write-up: [github.com/harnza/Carry-Caries](https://github.com/harnza/Carry-Caries) · Built by Hamza Asdairi")

if __name__ == "__main__":
    demo.launch()
