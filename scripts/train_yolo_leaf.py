"""OPTIONAL: train a YOLOv8 leaf detector for cluttered field photos (needs a GPU to be practical).

The default detector (vegetation index + watershed) works well for close-ups and
plain backgrounds. For real field photos with many overlapping leaves, train a
learned detector on PlantDoc, which has bounding boxes for leaves in the wild:

    git clone https://github.com/pratikkayal/PlantDoc-Object-Detection-Dataset
    pip install ultralytics
    python scripts/train_yolo_leaf.py --plantdoc PlantDoc-Object-Detection-Dataset

All PlantDoc labels are collapsed into one class "leaf": the detector only finds
leaves; the disease is decided by the classifier on each crop. The best weights are
copied to weights/leaf_yolo.pt, which the app picks up automatically.
"""
import argparse
import glob
import os
import shutil
import xml.etree.ElementTree as ET


def voc_to_yolo(xml_path):
    root = ET.parse(xml_path).getroot()
    W = float(root.find("size/width").text)
    H = float(root.find("size/height").text)
    lines = []
    for obj in root.findall("object"):
        b = obj.find("bndbox")
        x0, y0, x1, y1 = (float(b.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax"))
        if W <= 0 or H <= 0 or x1 <= x0 or y1 <= y0:
            continue
        lines.append(f"0 {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}")
    return lines


def build(plantdoc, out):
    for split_in, split_out in [("TRAIN", "train"), ("TEST", "val")]:
        os.makedirs(f"{out}/images/{split_out}", exist_ok=True)
        os.makedirs(f"{out}/labels/{split_out}", exist_ok=True)
        for xml in glob.glob(os.path.join(plantdoc, split_in, "*.xml")):
            stem = os.path.splitext(xml)[0]
            img = next((stem + e for e in (".jpg", ".JPG", ".jpeg", ".png") if os.path.exists(stem + e)), None)
            if img is None:
                continue
            try:
                lines = voc_to_yolo(xml)
            except Exception:
                continue
            base = os.path.basename(stem)
            shutil.copy(img, f"{out}/images/{split_out}/{base}{os.path.splitext(img)[1]}")
            open(f"{out}/labels/{split_out}/{base}.txt", "w").write("\n".join(lines))
    yaml = f"{out}/leaf.yaml"
    open(yaml, "w").write(f"path: {os.path.abspath(out)}\ntrain: images/train\nval: images/val\nnames:\n  0: leaf\n")
    return yaml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plantdoc", required=True)
    ap.add_argument("--out", default="data/plantdoc_yolo")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--model", default="yolov8n.pt")
    a = ap.parse_args()
    from ultralytics import YOLO

    yaml = build(a.plantdoc, a.out)
    model = YOLO(a.model)
    res = model.train(data=yaml, epochs=a.epochs, imgsz=640, batch=16, project="runs", name="leaf")
    best = os.path.join(res.save_dir, "weights", "best.pt")
    shutil.copy(best, "weights/leaf_yolo.pt")
    print("saved weights/leaf_yolo.pt")


if __name__ == "__main__":
    main()
