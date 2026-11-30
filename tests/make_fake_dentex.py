"""Build a tiny fake DENTEX-shaped dataset to smoke-test the pipeline without real data."""
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np

root = Path(sys.argv[1] if len(sys.argv) > 1 else "fake_dentex")
img_dir = root / "training_data" / "quadrant_enumeration_disease" / "xrays"
img_dir.mkdir(parents=True, exist_ok=True)
rng = random.Random(0)
cats3 = [{"id": 0, "name": "Impacted"}, {"id": 1, "name": "Caries"},
         {"id": 2, "name": "Periapical Lesion"}, {"id": 3, "name": "Deep Caries"}]
images, anns = [], []
aid = 0
for i in range(30):
    W, H = 1200, 600
    img = np.full((H, W, 3), 90, np.uint8)
    n = rng.randint(0, 3)
    for _ in range(n):
        x, y, w, h = rng.randint(50, 1000), rng.randint(50, 450), rng.randint(40, 120), rng.randint(40, 120)
        cv2.rectangle(img, (x, y), (x + w, y + h), (30, 30, 30), -1)  # dark "lesion"
        anns.append({"id": aid, "image_id": i, "bbox": [x, y, w, h], "category_id_1": 0,
                     "category_id_2": 0, "category_id_3": rng.choice([1, 3, 0])})
        aid += 1
    name = f"train_{i}.png"
    cv2.imwrite(str(img_dir / name), img)
    images.append({"id": i, "file_name": name, "width": W, "height": H})
json.dump({"images": images, "annotations": anns, "categories_1": [], "categories_2": [], "categories_3": cats3},
          open(root / "training_data" / "quadrant_enumeration_disease" / "train_quadrant_enumeration_disease.json", "w"))
print("fake dataset at", root)
