"""Tests for the DENTEX -> YOLO converter. No GPU, no real data, no PyTorch needed."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(*args):
    subprocess.run([sys.executable, *map(str, args)], check=True, capture_output=True, text=True)


def build(tmp_path, mode):
    fake = tmp_path / "fake_dentex"
    out = tmp_path / "yolo"
    run(ROOT / "tests" / "make_fake_dentex.py", fake)
    run(ROOT / "src" / "prepare_dentex.py", "--dentex-root", fake, "--out", out, "--mode", mode)
    return fake, out


def test_split_covers_every_image_once(tmp_path):
    _, out = build(tmp_path, "two")
    names = [p.name for split in ("train", "val", "test") for p in (out / "images" / split).iterdir()]
    assert len(names) == 30 and len(set(names)) == 30


def test_only_caries_classes_are_kept(tmp_path):
    fake, out = build(tmp_path, "two")
    coco = json.load(open(next(fake.rglob("*.json"))))
    wanted = sum(a["category_id_3"] in (1, 3) for a in coco["annotations"])  # Caries, Deep Caries
    lines = [l for p in (out / "labels").rglob("*.txt") for l in p.read_text().splitlines() if l]
    assert len(lines) == wanted
    assert {l.split()[0] for l in lines} <= {"0", "1"}


def test_boxes_are_normalized(tmp_path):
    _, out = build(tmp_path, "caries")
    for p in (out / "labels").rglob("*.txt"):
        for line in p.read_text().splitlines():
            c, *xywh = line.split()
            assert c == "0"
            assert all(0.0 <= float(v) <= 1.0 for v in xywh)


def test_unlabeled_images_with_same_name_are_ignored(tmp_path):
    fake = tmp_path / "fake_dentex"
    run(ROOT / "tests" / "make_fake_dentex.py", fake)
    decoy = fake / "unlabeled"
    decoy.mkdir()
    (decoy / "train_0.png").write_bytes(b"not an x-ray")  # same file name, different folder
    out = tmp_path / "yolo"
    run(ROOT / "src" / "prepare_dentex.py", "--dentex-root", fake, "--out", out, "--mode", "two")
    copied = next(out.rglob("train_0.png"))
    assert copied.read_bytes() != b"not an x-ray"
