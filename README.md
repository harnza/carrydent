# Carry

Find suspected caries on panoramic dental X-rays and sort each lesion into **Watch** (shallow caries) or **Drill** (deep caries).

### [Try it live in your browser](https://huggingface.co/spaces/hamzaasdairi/carry)
Nothing to install. Your X-ray never leaves your device: the model runs inside the page.

![Carry reading a panoramic X-ray: 7 Watch and 2 Drill lesions flagged](docs/img/demo_conf_045.jpg)

Commercial dental AI now reads X-rays in thousands of offices, and the most common complaint from dentists is false alarms: cervical burnout, radiolucent fillings and overlapping contacts flagged as decay. A false alarm in a dental chair can turn into a filling. Carry is an open model trained on the public DENTEX dataset, with its false alarms measured and reported rather than hidden.

> Educational research project. Not a medical device and not a diagnostic tool.

## Use the website

1. Open **[huggingface.co/spaces/hamzaasdairi/carry](https://huggingface.co/spaces/hamzaasdairi/carry)**. Nothing to install, works on a laptop or phone.
2. Click one of the three example X-rays, or **Upload an X-ray** (a panoramic X-ray, PNG or JPG).
3. The first time, the page downloads the model once (about 40 MB). After that each X-ray takes a few seconds, longer on phones.
4. Read the result:
   - **Orange box, Watch**: suspected shallow caries, the kind often monitored or remineralized.
   - **Red box, Drill**: suspected deep caries, the kind often restored.
   - The number on each box is the model's confidence, from 0 to 1.
   - The **Findings** panel counts Watch and Drill lesions and lists each one.
5. Move the **Minimum confidence** slider to choose how sure the model must be before it flags a lesion (see below).

### The minimum confidence slider

The model gives every possible lesion a confidence score from 0 to 1. The slider sets the cut-off: only lesions scoring at or above it are drawn. The same X-ray at two settings:

| Minimum confidence 0.45 | Minimum confidence 0.90 |
|---|---|
| ![9 lesions flagged at 0.45](docs/img/demo_conf_045.jpg) | ![1 lesion flagged at 0.90](docs/img/demo_conf_090.jpg) |
| 9 flagged: 7 Watch, 2 Drill | 1 flagged: the deep lesion it is surest about (0.96) |

*(These screenshots show the slider's earlier label, "Sensitivity".)*

- **Lower it** to catch more lesions. You also get more false alarms, and neighboring boxes start to overlap, as on the upper left teeth above.
- **Raise it** to keep only what the model is surest about. Fewer false alarms, but real lesions disappear.
- **0.25** is the default, and the setting used for the test results below: about 6 in 10 lesions found, about 2 false alarms per X-ray.

This X-ray is from the held-out test set, and the DENTEX dentists marked 9 lesions on it. No setting is right for every case. That trade-off between missing decay and over-calling it is the overtreatment question this project is about.

**Rules for reading the output**
- It is a research demo, not a diagnosis. Never use it to decide on treatment.
- Expect misses: on X-rays it had never seen, it found about 6 in 10 lesions.
- Expect false alarms: about 2 per X-ray on average.
- It was trained only on **panoramic** X-rays. Bitewings, periapicals, photos of teeth or anything else will give meaningless results.
- Your X-ray is processed in your own browser and is not uploaded anywhere.

The page's code is in `docs/` (`index.html` and `carry-core.js`). It uses [ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/) to run the model in the browser.

## Install

```bash
git clone https://github.com/harnza/Carry-Caries.git
cd Carry-Caries
pip install -r requirements.txt
```

Training needs a GPU. If you do not have one, use the Colab notebook below (free T4 GPU).

## Use

**In Colab (easiest).** Open `notebooks/carry_colab.ipynb`, set the runtime to T4 GPU, and choose Run all. It downloads DENTEX, trains, scores the test set and saves everything to your Google Drive. About 45 minutes.

**From the command line:**

```bash
python src/prepare_dentex.py --dentex-root /path/to/DENTEX --out data/yolo --mode two
python src/train.py --data data/yolo/data.yaml --device 0 --time 0.6
python src/evaluate.py --weights runs/detect/runs/caries_two/weights/best.pt --data data/yolo/data.yaml
```

`evaluate.py` prints the scores, writes `results/test_report.json`, and saves every X-ray with a miss or a false alarm to `results/misses/` and `results/false_alarms/` (green = dentist's box, red = model's box).

**From Python, on one X-ray:**

```python
from ultralytics import YOLO

model = YOLO("best.pt")
r = model.predict("xray.png", imgsz=1024, conf=0.25)[0]
for box, conf, cls in zip(r.boxes.xyxy, r.boxes.conf, r.boxes.cls):
    label = {"caries": "Watch", "deep_caries": "Drill"}[model.names[int(cls)]]
    print(label, round(float(conf), 2), [round(v) for v in box.tolist()])
```

Each line is one suspected lesion: `Watch` or `Drill`, the confidence, and the box corners in pixels.

The trained model is not committed here. The website's copy (`carry.onnx`, ONNX format) is in the [Hugging Face Space](https://huggingface.co/spaces/hamzaasdairi/carry/tree/main). It is derived from DENTEX, so it carries the same non-commercial share-alike license.

## What it handles

**Three labels on every box.** DENTEX gives each box a quadrant, a tooth number and a diagnosis (`category_id_1/2/3`). `prepare_dentex.py` reads only the diagnosis, and matches it by name ("Caries", "Deep Caries") instead of by id, so a release that reorders the categories does not silently swap classes.

**Images with the same file name.** The DENTEX download includes several folders (quadrant-only, enumeration, unlabeled) whose images reuse names like `train_0.png`. The converter only looks for images next to the diagnosis annotation file, so it never pairs a label with the wrong X-ray. There is a test for this.

**Patient-level split.** Each panoramic is a different patient, so splitting by image keeps the same mouth out of both training and test. Split is 70 / 15 / 15 with a fixed seed, and the test set is scored once, at the end.

**Augmentation that makes sense for radiographs.** X-rays have no color, so hue and saturation jitter are off and only brightness varies. Horizontal flips are on (lesions occur on both sides of the jaw). Vertical flips are off (upper and lower arches look different, and an upside-down jaw is not a realistic image).

**Lenient matching for fuzzy lesions.** Caries has soft edges, and two dentists rarely draw the same box. A prediction counts as a hit at IoU 0.3 instead of the usual 0.5. Both are reported.

## What "watch or drill" means

Caries is demineralization of the tooth. On an X-ray it shows up radiolucent, darker than healthy enamel and dentin, because less mineral absorbs fewer X-rays.

Depth decides treatment. A lesion that has not reached far into dentin can often be monitored or remineralized with fluoride, which is the core of minimal intervention dentistry. A lesion that reaches deep into dentin, toward the pulp, usually needs a restoration. DENTEX annotators labeled these separately as *caries* and *deep caries*, and Carry keeps that split: shallow is **Watch**, deep is **Drill**.

Treat this as a research triage idea, not a treatment call. Panoramic X-rays blur and overlap teeth, so they show depth poorly, and real treatment decisions also depend on the clinical exam, the patient's caries risk and whether the lesion is active.

## Results

Held-out test set: 105 X-rays, 399 lesions, never seen during training.

| Metric | Value |
|---|---|
| Lesion precision | 0.55 |
| Lesion recall | 0.53 |
| mAP@50 | 0.53 |
| mAP@50-95 | 0.35 |
| Lesions found (confidence ≥ 0.25, IoU ≥ 0.3) | 245 of 399 (61%) |
| False-alarm boxes per X-ray | 1.8 |
| X-rays with caries that got at least one flag | 89 of 94 (95%) |
| Caries-free X-rays left clean | 3 of 11 (27%) |

![Training curve](docs/training_curve.png)

**Reading these honestly.** The model rarely misses a mouth that has caries, but it misses about 4 in 10 individual lesions and raises almost 2 false alarms per X-ray. It flagged 8 of the 11 caries-free X-rays. That is the overtreatment risk this project set out to measure. Only 11 test X-rays were caries-free, so that last number is very uncertain. Lesion metrics count caries and deep caries together; per-class results are on the roadmap.

### Error analysis
_In progress: each false alarm and miss in the test gallery is being tagged by likely cause (cervical burnout, radiolucent restoration, overlapping contacts, other)._

## Tests

```bash
pip install pytest
pytest
node tests/test_carry_core.js
```

The tests run against `tests/make_fake_dentex.py`, which builds a small fake dataset with the same folder layout and three-label JSON as DENTEX, so they need no GPU, no PyTorch and no real X-rays. They check that every image lands in exactly one split, that only caries and deep caries are kept, that boxes are normalized, and that an unrelated image with the same file name is never picked up. `test_carry_core.js` checks the website's box decoding: letterbox geometry, mapping boxes back to the original X-ray, and per-class duplicate removal.

## Roadmap

- Finish the false-alarm audit and report causes
- Per-class results: how well it separates Watch from Drill
- Tooth numbering (DENTEX has FDI labels), so output reads "deep caries on 36" instead of a box
- Longer training and a larger model
- Bitewing X-rays, the clinical standard for caries

## Limitations

- Panoramics are not the clinical standard for caries; bitewings are. Results do not transfer to bitewings.
- Labels come from a small number of annotators, and dentists disagree on caries more than on most findings.
- 30 minutes of training on 495 images, and a small test set.

## Data and citation

DENTEX: Hamamci, I. E., et al. *DENTEX: Dental Enumeration and Tooth Pathosis Detection Benchmark for Panoramic X-ray.* arXiv:2305.19112 (2023). Panoramic X-rays from three institutions, CC BY-NC-SA 4.0. Carry uses the 705 X-rays with diagnosis labels (2,189 caries and 578 deep caries boxes).

## License

Code: MIT. DENTEX data, and the model and X-ray images derived from it: CC BY-NC-SA 4.0 (non-commercial, share-alike).
