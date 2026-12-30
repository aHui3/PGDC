# PGDC

PGDC detects and counts objects from an English query. It returns a count and scored boxes in the original image coordinates. This repository contains the inference network, prompt processing and FSCD-147 evaluation code. It does not include training code.

| Mode | Inputs | Prediction |
| --- | --- | --- |
| `twopass` (default) | Image and text | Select exemplars from the first pass, then detect with both prompts |
| `text` | Image and text | Use the first pass alone |
| `exemplar` | Image, text and one to three boxes | Fuse text with the supplied visual examples |

## Environment

Run the commands from the repository root. The reference evaluation used Python 3.8.5, PyTorch 2.4.1, torchvision 0.19.1, CUDA 11.8 and FP32 on an RTX 4090. CPU inference is supported.

```bash
conda create -n pgdc python=3.8 -y
conda activate pgdc
# For CUDA 11.8. Skip this line for the default PyTorch build.
python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
```

## Checkpoints

Download the PGDC detector separately and save it as `weights/best_twopass_mae_conf_0.3.pt`. The detector uses the EMA parameters from epoch 58. Download [MobileCLIP-B (LT)](https://github.com/apple-aiml-research/ml-mobileclip) from Apple for text encoding.

```bash
mkdir -p weights
curl -fL https://docs-assets.developer.apple.com/ml-research/datasets/mobileclip/mobileclip_blt.pt \
  -o weights/mobileclip_blt.pt
```

```text
weights/
  best_twopass_mae_conf_0.3.pt
  mobileclip_blt.pt
```

Both programs accept `--weights` and `--text-weights` as individual file paths. No additional YOLOE checkpoint, precomputed text vectors or training checkout is required. Use checkpoints from trusted sources only.

The [loader](pgdc/checkpoint.py) reads the original PGDC checkpoint after checking its SHA-256 digest. It maps the saved EMA layers to the named inference modules and loads them strictly. It also accepts a plain PGDC inference state dictionary. The expected SHA-256 for Apple's file is `670844f7a886dd6eff7a9285adfc53f3d3c889c03bfc8354010cb5c6bf27441a`.

## Single-image inference

```bash
python predict.py image.jpg --text "red apples" --device cpu
```

Replace `image.jpg` with your own image. Omit `--device` for automatic device selection. This example requires only the two checkpoints and an image.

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

For a quick check, the reference CPU run counted 30 strawberries in the first example with the default settings. Use one to three `--box` arguments in exemplar mode. Coordinates are in pixels before resizing. Single-image prediction uses a 640 × 640 canvas. Benchmark evaluation uses rectangular batches, so results can differ for the same image.

## Reproduce the FSCD-147 results

Download [FSC-147](https://github.com/cvlab-stonybrook/LearningToCountEverything#dataset-download) and obtain the [FSCD-147 bounding box annotations](https://github.com/VinAIResearch/Counting-DETR#installation) from Counting-DETR. Set `--fscd` to the directory containing the two instances JSON files. Keep the image filenames unchanged. The directory layout is shown below. The evaluator also accepts images organized as `images/val/*.jpg` and `images/test/*.jpg`.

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

`ImageClasses_FSC147.txt` supplies one query per image. The evaluator encodes all 147 distinct names together in order of first appearance, then reuses the vectors for both splits. The FSC exemplar file is read only in exemplar mode. Both counting and localization use the bounding boxes from FSCD-147 as ground truth.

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

## How inference works

1. The [text encoder](pgdc/text.py) loads the text tower of MobileCLIP-B (LT) and normalizes the 512-dimensional query vector. The [detector](pgdc/network.py) applies RepRTA to this vector and computes the image pyramid at strides 8, 16 and 32.
2. In the first pass, the text prompt guides the feature enhancement blocks (PFEM) before the classification head. The [predictor](pgdc/inference.py) ranks the surviving boxes and converts up to three into a single visual prompt mask.
3. For the second pass, the visual prompt encoder pools image features inside this mask. CPFM fuses the visual token with the text token. The resulting prompt guides PFEM and classification at all three scales. In exemplar mode the provided boxes supply the mask directly.
4. The [evaluator](evaluate.py) restores image coordinates and computes [counting and localization metrics](pgdc/metrics.py). Run `python -m unittest discover -s tests -v` to check the geometry, prompt selection, fallback and AP matching without model files.

## Acknowledgments

The detector adapts [YOLOE](https://github.com/THU-MIG/yoloe) and Ultralytics components. See the [AGPL-3.0 license](https://github.com/THU-MIG/yoloe/blob/main/LICENSE). The text encoder is adapted from [ML-MobileCLIP](https://github.com/apple/ml-mobileclip) and uses the OpenCLIP tokenizer. See the MobileCLIP [code license](https://github.com/apple/ml-mobileclip/blob/1140b8d197e4ed7d56b3a92216ded98bb1c2ac87/LICENSE), [weight terms](https://github.com/apple/ml-mobileclip/blob/1140b8d197e4ed7d56b3a92216ded98bb1c2ac87/LICENSE_weights_data) and [acknowledgments](https://github.com/apple/ml-mobileclip/blob/1140b8d197e4ed7d56b3a92216ded98bb1c2ac87/ACKNOWLEDGEMENTS).
