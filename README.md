# Carry

**Caries detection and watch-or-drill triage on panoramic dental X-rays.**

A deep learning model that flags suspected carious lesions on panoramic radiographs and sorts each one by severity: shallow caries (a candidate to monitor or remineralize) versus deep caries (a candidate for restorative evaluation). Trained on the public DENTEX dataset (MICCAI 2023). Built by Hamza Asdairi, pre-dental, Biochemistry @ Thomas Jefferson University.

> Educational research project. Not a medical device and not a diagnostic tool.

## Why
Commercial dental AI is now in thousands of offices, and with it has come a public argument about whether these tools push patients toward unnecessary treatment. Dentists report the same false alarms again and again: cervical burnout, radiolucent restorations and overlapping contacts read as caries.

Carry asks two questions instead of one:
1. **Where is the caries?** Detect suspected lesions.
2. **Watch or drill?** Separate shallow lesions from deep ones, in the spirit of minimal intervention dentistry.

It also reports honestly how often the model raises false alarms, because a false alarm in a dental chair can become a filling.

## Data
- **DENTEX** (Hamamci et al., 2023): panoramic X-rays from three institutions, labeled with quadrant, tooth number (FDI) and diagnosis. License CC BY-NC-SA 4.0.
- Used here: the 705 X-rays with diagnosis labels. Two classes kept: caries (2,189 boxes) and deep caries (578 boxes). Impacted teeth and periapical lesions are ignored.
- Split by patient, seed 42: 495 train, 105 validation, 105 test. The test set was used once, at the end.

## Method
- YOLO11-s (pretrained) fine-tuned at 1024 px for 29 epochs (about 30 minutes on a free Colab T4 GPU).
- Augmentation chosen for radiographs: brightness jitter only (X-rays have no color), horizontal flips (lesions occur on both sides), no vertical flips (upper and lower arches differ).

## Results (held-out test set, 105 X-rays, 399 lesions)

| Metric | Value |
|---|---|
| Lesion precision | 0.55 |
| Lesion recall | 0.53 |
| mAP@50 | 0.53 |
| mAP@50-95 | 0.35 |
| Lesions found (confidence ≥ 0.25, IoU ≥ 0.3) | 245 of 399 (61%) |
| False-alarm boxes per X-ray | 1.8 |
| X-ray level sensitivity (X-rays with caries that got at least one flag) | 89 of 94 (95%) |
| X-ray level specificity (caries-free X-rays left clean) | 3 of 11 (27%) |

![Training curve](docs/training_curve.png)

**Reading these honestly**
- The model rarely misses a mouth that has caries (95%), but it misses about 4 in 10 individual lesions.
- It raises almost 2 false alarms per X-ray, and it flagged 8 of the 11 caries-free X-rays. That is exactly the overtreatment risk this project set out to measure. Only 11 test X-rays were caries-free, so the specificity estimate is very uncertain.
- Lesion metrics treat caries and deep caries together. Per-class results are a next step.

### Error analysis
_In progress: each false alarm and miss in the test gallery is being tagged by likely cause (cervical burnout, radiolucent restoration, overlapping contacts, other)._

## Limitations
- Panoramic X-rays are not the clinical standard for caries; bitewings are. Results do not transfer to bitewings.
- Panoramics show lesion depth poorly, so the watch/drill split is a research suggestion, not a treatment recommendation.
- Labels come from a small number of annotators, and caries labeling has well-documented disagreement between examiners.
- Short training run and a small test set.

## Run it
Easiest: open `notebooks/carry_colab.ipynb` in Google Colab with a T4 GPU and choose Runtime > Run all. Outputs save to Google Drive.

Locally:
```bash
pip install -r requirements.txt
python src/prepare_dentex.py --dentex-root /path/to/DENTEX --out data/yolo --mode two
python src/train.py --data data/yolo/data.yaml --device 0 --time 0.6
python src/evaluate.py --weights runs/detect/runs/caries_two/weights/best.pt --data data/yolo/data.yaml
```
Demo: copy `best.pt` into `app/` and run `python app/app.py`.

## Citation
Hamamci, I. E., et al. DENTEX: Dental Enumeration and Tooth Pathosis Detection Benchmark for Panoramic X-ray. arXiv:2305.19112 (2023).

## License
Code: MIT. The DENTEX data and any model weights trained on it fall under CC BY-NC-SA 4.0 (non-commercial, share-alike), which is why weights are not committed here.
