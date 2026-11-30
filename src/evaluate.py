"""
Evaluate a trained model on the held-out TEST split (never used during training).

Reports two levels:
1. Lesion level (standard detection): precision, recall, mAP50, mAP50-95.
2. Image level (closer to how a dentist thinks): "does this X-ray contain caries?"
   -> sensitivity, specificity, at the chosen confidence threshold.

Also saves a gallery of the worst misses and false alarms so you can look at
WHY the model fails. That error analysis is the most interesting part to write up.

  python src/evaluate.py --weights runs/caries_yolo11s/weights/best.pt --data data/yolo/data.yaml
"""
import argparse
import json
from pathlib import Path

import cv2
import yaml
from ultralytics import YOLO


def iou(a, b):
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def read_gt(label_path: Path, W: int, H: int):
    boxes = []
    if label_path.exists():
        for line in label_path.read_text().splitlines():
            if not line.strip():
                continue
            c, cx, cy, w, h = map(float, line.split())
            boxes.append((int(c), (cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H))
    return boxes


def draw(img, gt, pred, path):
    out = img.copy()
    for _, x0, y0, x1, y1 in gt:  # ground truth: green
        cv2.rectangle(out, (int(x0), int(y0)), (int(x1), int(y1)), (0, 200, 0), 3)
    for _, conf, x0, y0, x1, y1 in pred:  # prediction: red
        cv2.rectangle(out, (int(x0), int(y0)), (int(x1), int(y1)), (0, 0, 255), 2)
        cv2.putText(out, f"{conf:.2f}", (int(x0), max(0, int(y0) - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    cv2.imwrite(str(path), out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou-match", type=float, default=0.3,
                    help="IoU to count a predicted box as hitting a lesion (lenient: lesion borders are fuzzy)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    out = Path(args.out)
    (out / "misses").mkdir(parents=True, exist_ok=True)
    (out / "false_alarms").mkdir(parents=True, exist_ok=True)

    model = YOLO(args.weights)

    # 1) standard detection metrics on the test split
    m = model.val(data=args.data, split="test", imgsz=args.imgsz, device=args.device,
                  project=str(out), name="ultralytics_test", plots=True)
    lesion = {
        "precision": float(m.box.mp), "recall": float(m.box.mr),
        "mAP50": float(m.box.map50), "mAP50_95": float(m.box.map),
    }

    # 2) image-level + lesion-level counts at a fixed threshold
    cfg = yaml.safe_load(open(args.data))
    root = Path(cfg["path"])
    img_dir = root / cfg["test"]
    lbl_dir = root / cfg["test"].replace("images", "labels")
    tp_img = fn_img = fp_img = tn_img = 0
    hit_lesions = total_lesions = fp_boxes = 0
    per_image = []
    for ip in sorted(img_dir.iterdir()):
        img = cv2.imread(str(ip))
        H, W = img.shape[:2]
        gt = read_gt(lbl_dir / (ip.stem + ".txt"), W, H)
        r = model.predict(str(ip), imgsz=args.imgsz, conf=args.conf, device=args.device, verbose=False)[0]
        pred = [(int(c), float(s), *map(float, b)) for b, s, c in
                zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist())]

        matched_pred = set()
        misses = 0
        for g in gt:
            best = max(range(len(pred)), key=lambda j: iou(g[1:], pred[j][2:]), default=None)
            if best is not None and iou(g[1:], pred[best][2:]) >= args.iou_match:
                hit_lesions += 1
                matched_pred.add(best)
            else:
                misses += 1
        total_lesions += len(gt)
        fps = len(pred) - len(matched_pred)
        fp_boxes += fps

        has_gt, has_pred = bool(gt), bool(pred)
        tp_img += has_gt and has_pred
        fn_img += has_gt and not has_pred
        fp_img += (not has_gt) and has_pred
        tn_img += (not has_gt) and (not has_pred)
        per_image.append({"image": ip.name, "gt": len(gt), "pred": len(pred), "missed": misses, "false_pos": fps})
        if misses:
            draw(img, gt, pred, out / "misses" / ip.name)
        if fps:
            draw(img, gt, pred, out / "false_alarms" / ip.name)

    def safe(a, b):
        return a / b if b else None

    report = {
        "weights": args.weights,
        "conf_threshold": args.conf,
        "lesion_level_ultralytics": lesion,
        "lesion_level_at_threshold": {
            "lesions": total_lesions, "found": hit_lesions,
            "sensitivity": safe(hit_lesions, total_lesions),
            "false_positive_boxes_per_image": safe(fp_boxes, len(per_image)),
        },
        "image_level": {
            "TP": tp_img, "FN": fn_img, "FP": fp_img, "TN": tn_img,
            "sensitivity": safe(tp_img, tp_img + fn_img),
            "specificity": safe(tn_img, tn_img + fp_img),
            "note": "specificity is unreliable if few test images are caries-free",
        },
        "per_image": per_image,
    }
    json.dump(report, open(out / "test_report.json", "w"), indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != "per_image"}, indent=2))
    print(f"Error gallery: {out / 'misses'} and {out / 'false_alarms'}  (green = dentist, red = model)")


if __name__ == "__main__":
    main()
