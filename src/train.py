"""
Fine-tune a YOLO11 detector on the prepared data.

  python src/train.py --data data/yolo/data.yaml --model yolo11s.pt --epochs 100 --imgsz 1024

Notes on choices:
- imgsz 1024: panoramics are ~3000 px wide and caries are small. 640 throws away
  too much detail. Go to 1280 if GPU memory allows (Colab T4: use batch 4).
- Color augmentation is off because X-rays are grayscale; HSV jitter only adds noise.
- Horizontal flip is fine: a lesion is a lesion on either side of the jaw.
- Vertical flip is off: upper and lower arches look different, flipped jaws are unrealistic.
"""
import argparse

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="yolo11s.pt")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--patience", type=int, default=25)
    ap.add_argument("--device", default=None, help="0 for GPU, cpu for CPU")
    ap.add_argument("--name", default="caries_two")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--time", type=float, default=None, help="hard cap on training time in hours (overrides epochs)")
    args = ap.parse_args()

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=args.patience,
        device=args.device,
        project="runs",
        name=args.name,
        seed=args.seed,
        deterministic=True,
        hsv_h=0.0, hsv_s=0.0, hsv_v=0.2,   # grayscale: brightness only
        fliplr=0.5, flipud=0.0,
        degrees=5.0, translate=0.1, scale=0.3,
        mosaic=1.0, close_mosaic=10,
        plots=True,
        **({"time": args.time} if args.time else {}),
    )


if __name__ == "__main__":
    main()
