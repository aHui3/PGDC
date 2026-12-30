# PGDC

Inference code for open-vocabulary detection and counting. PGDC takes an image and an English query. It returns a count and scored bounding boxes in the original image coordinates.

The default **two-pass** mode uses the strongest text detections as visual exemplars. You can also use a single text pass or supply your own exemplar boxes. All three modes use the same checkpoint.

## Model files

This release contains the inference and evaluation code. The weights are not included. To run the model, use the SafeTensors files listed below. Place them in `weights/` or pass their directory with `--weights`.

## Quick start

Use a clean Python environment. The reference run used Python 3.8.5, PyTorch 2.4.1, torchvision 0.19.1, CUDA 11.8 and FP32. CPU inference is supported. Run these commands from the repository root.

```bash
python -m pip install -r requirements.txt
python predict.py image.jpg --text "red apples" --device cpu
```

Replace `image.jpg` with your image. Omit `--device` for automatic device selection. On a CUDA machine, install matching PyTorch and torchvision builds for your system before installing the other requirements.

The command prints the count and saves an annotated JPEG and a JSON file under `outputs/`. Each row in `boxes_xyxy_score` contains the left, top, right and bottom pixel coordinates followed by the confidence. Two-pass JSON also records the selected exemplars and whether the model fell back to the first pass.

## Examples with FSC-147

Set `FSC` to the FSC-147 dataset directory. The following examples use the same image and category. The box coordinates apply to the 384-scale version of image 296.

```bash
FSC=/path/to/FSC147_384_V2
IMAGE="$FSC/images_384_VarV2/296.jpg"

python predict.py "$IMAGE" --text strawberries
python predict.py "$IMAGE" --text strawberries --mode text
python predict.py "$IMAGE" --text strawberries --mode exemplar \
  --box 197 92 226 119 --box 259 236 275 253 --box 289 173 309 191
```

Use one to three `--box` arguments in exemplar mode. Coordinates are in pixels before resizing. Single-image prediction uses a 640 × 640 canvas. Benchmark evaluation uses rectangular batches, so results can differ for the same image.

## Reproduce the FSCD-147 results

Obtain FSC-147 and the FSCD-147 detection annotations separately. Keep the image filenames unchanged. The directory layout is shown below. The evaluator also accepts images organized as `images/val/*.jpg` and `images/test/*.jpg`.

```text
FSC147_384_V2/
  ImageClasses_FSC147.txt
  annotation_FSC147_384.json
  images_384_VarV2/
    296.jpg
    ...
FSCD-147/
  instances_val.json
  instances_test.json
```

`ImageClasses_FSC147.txt` supplies one query per image. The FSC exemplar file is read only in exemplar mode. Both counting and localization use the bounding boxes from FSCD-147 as ground truth.

```bash
python evaluate.py --fsc "$FSC" --fscd /path/to/FSCD-147 \
  --split both --modes text twopass exemplar --batch 16 --device cuda:0
```

Use `--split test --modes twopass` for the main test result alone. The output directory defaults to `outputs/metrics/` and contains per-image counts and a summary CSV.

### Evaluation protocol

- Resize the long side to 640 pixels. Form aspect-ratio-sorted batches of 16 with stride-32 padding. Keep the batch size fixed for comparisons.
- In two-pass mode, apply NMS at IoU 0.70 with confidence above 0.001, take up to three boxes and rasterize their union at stride 8. The second forward pass fuses the text query with the visual prompt. An empty prompt keeps the first-pass predictions.
- The final score cutoff is 0.30. All modes use single-query NMS at IoU 0.70. Counts include up to 5,000 detections. ME in the CSV is the mean predicted count minus the true count.
- AP uses a single foreground category, up to 1,100 valid boxes per image after score filtering, 101 recall levels and IoUs from 0.50 to 0.95 in steps of 0.05. AP50 uses IoU 0.50. Both are reported as percentages.

## Files and acknowledgments

The [detector](pgdc/network.py) implements the YOLOE image pyramid, visual prompt embedding, CPFM and PFEM. The [inference paths](pgdc/inference.py) share the same preprocessing and postprocessing. The [text encoder](pgdc/text.py) uses precomputed FSC-147 vectors for exact category matches and the MobileCLIP-B(LT) text tower for other queries. No separate YOLOE checkout is needed.

| Files in `weights/` | Contents |
|---|---|
| `pyramid.safetensors`, `head.safetensors` | PGDC detector and prompt modules |
| `fsc147.safetensors` | 147 precomputed text features |
| `text-0.safetensors` through `text-2.safetensors` | MobileCLIP-B(LT) text encoder for new phrases |

The detector adapts [YOLOE](https://github.com/THU-MIG/yoloe) and Ultralytics components. See the [AGPL-3.0 license](https://github.com/THU-MIG/yoloe/blob/main/LICENSE). The text encoder is adapted from [ML-MobileCLIP](https://github.com/apple/ml-mobileclip) and uses the OpenCLIP tokenizer. See the MobileCLIP [code license](https://github.com/apple/ml-mobileclip/blob/1140b8d197e4ed7d56b3a92216ded98bb1c2ac87/LICENSE), [weight terms](https://github.com/apple/ml-mobileclip/blob/1140b8d197e4ed7d56b3a92216ded98bb1c2ac87/LICENSE_weights_data) and [acknowledgments](https://github.com/apple/ml-mobileclip/blob/1140b8d197e4ed7d56b3a92216ded98bb1c2ac87/ACKNOWLEDGEMENTS).
