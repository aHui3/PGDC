"""Read the PGDC EMA without importing the original training project."""
import hashlib
import pickle
from pathlib import Path

import torch
from torch import nn


WEIGHTS = Path(__file__).resolve().parents[1] / "weights"
DETECTOR = WEIGHTS / "best_twopass_mae_conf_0.3.pt"
TEXT_ENCODER = WEIGHTS / "mobileclip_blt.pt"

# Only the original, verified checkpoint needs full-module deserialization.
ORIGINAL_SHA256 = "9ebb0d3bba532d9590e60a7ae8be4929901f2e78862fdf44fb07787734a45151"


class _EMAPickle:
    class Unpickler(pickle.Unpickler):
        def find_class(self, module, name):
            # Only the saved parameters and buffers are needed, never the training methods.
            if module.startswith(("ultralytics.", "fsc147_", "torch.nn.")):
                return nn.Module
            return super().find_class(module, name)


def load_detector(path):
    """Load an inference state dict or map the original YOLOE graph to named PGDC stages."""
    with open(path, "rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            digest.update(chunk)
        stream.seek(0)
        if digest.hexdigest() != ORIGINAL_SHA256:
            return torch.load(stream, map_location="cpu", weights_only=True)
        checkpoint = torch.load(stream, map_location="cpu", pickle_module=_EMAPickle, weights_only=False)

    stages = {
        0: "stem.0", 1: "stem.1", 2: "stem.2", 3: "p3.0", 4: "p3.1",
        5: "p4.0", 6: "p4.1", 7: "p5.0", 8: "p5.1", 9: "p5.2",
        12: "top4", 15: "top3", 16: "down3", 18: "bottom4", 19: "down4", 21: "bottom5",
    }
    state = {}
    for key, value in checkpoint["ema"].state_dict().items():
        if key.startswith("model."):
            _, layer, subkey = key.split(".", 2)
            if layer == "22":
                key = "head." + subkey.replace("reprta.m.", "reprta.")
            else:
                key = f"pyramid.{stages[int(layer)]}.{subkey}"
        state[key] = value
    return state
