"""
Re-train models/emergency_cls.pt (emergency vs ordinary vehicle classifier).

Data: the Analytics Vidhya "Emergency vs Non-Emergency Vehicle Classification" set
(1,646 labelled images; emergency = ambulances, fire trucks and police cars), taken
from the public GitHub copy hahuja9/emergency_or_non_emergency_vehicle_classification.
Split 80/20 with seed 42, YOLO11s-cls fine-tuned for 15 epochs at 224 px.

Result of the run committed in models/ (validation, 329 images):
    threshold 0.8 -> recall 84%, false alarms 1.7%, precision 98%

Note: the photos are mostly Western/Indian vehicles at street level. On Taiwanese
CCTV footage brightly wrapped buses and trucks were misread as emergency vehicles, so
reason.py only alerts on flashing lights by default. Adding Taiwanese ambulance crops to
data/evcls/train/emergency and re-running this script is the next step.

Usage (from the repo root):
    python scripts/train_emergency_cls.py
"""
import csv
import random
import shutil
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
RAW = "https://raw.githubusercontent.com/hahuja9/emergency_or_non_emergency_vehicle_classification/master"
WORK = ROOT / "data" / "evcls_download"
DATA = ROOT / "data" / "evcls"


def fetch(url, dest):
    if not dest.exists():
        urllib.request.urlretrieve(url, dest)


def main():
    (WORK / "images").mkdir(parents=True, exist_ok=True)
    fetch(f"{RAW}/train.csv", WORK / "train.csv")
    rows = list(csv.DictReader(open(WORK / "train.csv")))
    with ThreadPoolExecutor(16) as ex:
        list(ex.map(lambda r: fetch(f"{RAW}/images/train/{r['image_names']}", WORK / "images" / r["image_names"]), rows))

    random.seed(42)
    random.shuffle(rows)
    n_val = int(len(rows) * 0.2)
    for i, r in enumerate(rows):
        split = "val" if i < n_val else "train"
        cls = "emergency" if r["emergency_or_not"] == "1" else "ordinary"
        out = DATA / split / cls
        out.mkdir(parents=True, exist_ok=True)
        shutil.copy(WORK / "images" / r["image_names"], out / r["image_names"])

    model = YOLO("yolo11s-cls.pt")
    model.train(data=str(DATA), epochs=15, imgsz=224, batch=32, project=str(ROOT / "runs"), name="evcls",
                exist_ok=True, plots=False)
    best = Path(model.trainer.best)
    (ROOT / "models").mkdir(exist_ok=True)
    shutil.copy(best, ROOT / "models" / "emergency_cls.pt")
    print("saved", ROOT / "models" / "emergency_cls.pt")


if __name__ == "__main__":
    main()
