"""Reproduce PGDC on FSCD-147 using the public image and annotation files."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

from pgdc.checkpoint import DETECTOR, TEXT_ENCODER
from pgdc.inference import Predictor, prepare
from pgdc.metrics import metrics


def batches(images, batch):
    """Match the rectangular batches of the paper, including half-stride padding."""
    images = sorted(images, key=lambda x: x["file_name"])
    ratios = np.array([x["height"] / x["width"] for x in images])
    order = ratios.argsort()
    for start in range(0, len(order), batch):
        ids = order[start:start + batch]
        ar = ratios[ids]
        sides = np.array([min(1., ar.max()), min(1., 1. / ar.min())])
        shape = np.ceil(sides * 640 / 32 + .5).astype(int) * 32
        yield [images[i] for i in ids], tuple(map(int, shape))


def save(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def evaluate(predictor, args, split, classes):
    data = json.loads((args.fscd / f"instances_{split}.json").read_text())
    images = args.fsc / "images_384_VarV2"
    if not images.is_dir():
        images = args.fsc / "images" / split
    annotations = None
    if "exemplar" in args.modes:
        annotations = json.loads((args.fsc / "annotation_FSC147_384.json").read_text())
    targets = defaultdict(list)
    for item in data["annotations"]:
        targets[item["image_id"]].append(item["bbox"])

    rows = []
    predictions = {mode: {} for mode in args.modes}
    for step, (group, shape) in enumerate(batches(data["images"], args.batch)):
        batch, phrases, geometry, prompts = [], [], [], []
        for record in group:
            name = record["file_name"]
            image = cv2.imread(str(images / name))
            if image is None or image.shape[:2] != (record["height"], record["width"]):
                raise ValueError(f"Expected the FSC-147 384-scale image at {images / name}")
            pixels, geo = prepare(image, shape)
            batch.append(pixels)
            geometry.append(geo)
            phrases.append(classes[name].strip())
            if annotations is not None:
                points = np.asarray(annotations[name]["box_examples_coordinates"][:3], dtype=np.float32)
                prompts.append(geo.prompts(np.column_stack((points.min(1), points.max(1)))))

        result = predictor.predict(torch.stack(batch), phrases, args.modes, prompts, args.conf)
        for i, record in enumerate(group):
            idx = record["id"]
            row = dict(image=record["file_name"], query=phrases[i], gt=len(targets[idx]))
            for mode in args.modes:
                pred = geometry[i].restore(result[mode][i]).numpy()
                predictions[mode][idx] = pred
                row[mode] = len(pred)
            if "twopass" in args.modes:
                row["fallback"] = int(result["fallback"][i])
            rows.append(row)
        if step % 10 == 0 or len(rows) == len(data["images"]):
            print(f"{split}  {len(rows)}/{len(data['images'])}", flush=True)

    save(args.output / f"{split}_counts.csv", rows)
    summary = []
    for mode in args.modes:
        row = dict(split=split, mode=mode, conf=args.conf, **metrics(predictions[mode], targets, args.conf))
        print(json.dumps(row), flush=True)
        summary.append(row)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fsc", required=True, type=Path, help="FSC-147 root")
    parser.add_argument("--fscd", required=True, type=Path, help="Directory containing instances_{split}.json")
    parser.add_argument("--weights", type=Path, default=DETECTOR, help="PGDC detector checkpoint (.pt)")
    parser.add_argument("--text-weights", type=Path, default=TEXT_ENCODER, help="Apple mobileclip_blt.pt")
    parser.add_argument("--split", choices=("val", "test", "both"), default="both")
    parser.add_argument("--modes", nargs="+", choices=("text", "twopass", "exemplar"), default=["twopass"])
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--conf", type=float, default=.30)
    parser.add_argument("--output", type=Path, default=Path("outputs/metrics"))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    predictor = Predictor(args.device, args.weights, args.text_weights)
    labels = (args.fsc / "ImageClasses_FSC147.txt").read_text().splitlines()
    classes = dict(line.strip().split(maxsplit=1) for line in labels if line.strip())
    # Encode all 147 categories in a single batch in order of first appearance.
    predictor.queries(list(dict.fromkeys(classes.values())))
    summary = []
    for split in (("val", "test") if args.split == "both" else [args.split]):
        summary.extend(evaluate(predictor, args, split, classes))
        save(args.output / "summary.csv", summary)


if __name__ == "__main__":
    main()
