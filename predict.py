"""Detect and count one text query in an image, optionally with exemplar boxes."""
import argparse
import json
from pathlib import Path

import cv2
import torch

from pgdc.checkpoint import DETECTOR, TEXT_ENCODER
from pgdc.inference import Predictor, prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--text", required=True, help="English category or phrase")
    parser.add_argument("--mode", choices=("twopass", "text", "exemplar"), default="twopass")
    parser.add_argument("--box", action="append", nargs=4, type=float, metavar=("X1", "Y1", "X2", "Y2"),
                        help="Original image pixels. Repeat for up to three exemplars.")
    parser.add_argument("--conf", type=float, default=.30)
    parser.add_argument("--weights", type=Path, default=DETECTOR, help="PGDC detector checkpoint (.pt)")
    parser.add_argument("--text-weights", type=Path, default=TEXT_ENCODER, help="Apple mobileclip_blt.pt")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    if args.mode == "exemplar" and not 1 <= len(args.box or []) <= 3:
        parser.error("Exemplar mode requires one to three --box arguments.")
    if args.box and args.mode != "exemplar":
        parser.error("Use --mode exemplar with --box.")
    image = cv2.imread(str(args.image))
    if image is None:
        parser.error(f"Cannot read {args.image}")

    pixels, geo = prepare(image)
    predictor = Predictor(args.device, args.weights, args.text_weights)
    prompts = [geo.prompts(args.box)] if args.box else None
    predictions = predictor.predict(pixels[None], [args.text], [args.mode], prompts, args.conf)
    boxes = geo.restore(predictions[args.mode][0])
    report = dict(query=args.text, mode=args.mode, confidence=args.conf, count=len(boxes),
                  boxes_xyxy_score=boxes.tolist())
    if args.mode == "twopass":
        report["pass1_exemplars_xyxy_score"] = geo.restore(predictions["first"][0][:3]).tolist()
        report["fallback"] = predictions["fallback"][0]
    elif args.box:
        report["exemplars_xyxy"] = args.box

    for x1, y1, x2, y2 in boxes[:, :4].round().int().tolist():
        cv2.rectangle(image, (x1, y1), (x2, y2), (38, 218, 255), 2)
    label = f"{args.text}  {len(boxes)}"
    width = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, .65, 2)[0][0]
    cv2.rectangle(image, (0, 0), (width + 20, 36), (28, 32, 44), -1)
    cv2.putText(image, label, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 2, cv2.LINE_AA)
    args.output.mkdir(parents=True, exist_ok=True)
    stem = args.output / f"{args.image.stem}_{args.mode}"
    Path(f"{stem}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not cv2.imwrite(f"{stem}.jpg", image):
        raise OSError(f"Could not save {stem}.jpg")
    print(f"{label}\n{stem}.json\n{stem}.jpg")


if __name__ == "__main__":
    main()
