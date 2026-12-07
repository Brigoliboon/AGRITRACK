import hashlib
import io
import json
from pathlib import Path
from threading import Lock

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
NAMES = ("SRGAN", "SR3", "SwinIR")
LOCK = Lock()
SEED = 85000


def tile_seed(tile_x=0, tile_y=0, base=SEED):
    # Deterministic per-tile SR3 noise seed; tile (0, 0) keeps the original seed.
    return base + 100003 * tile_y + tile_x


def to_rgb(image):
    """Convert any decoded image to 8-bit RGB without discarding data.

    Transparent pixels are composited onto white. 16-bit and float images are
    scaled to 0-255 (not clipped).
    """
    mode = image.mode
    if mode.startswith("I;16") or mode in ("I", "F"):
        data = np.asarray(image, dtype=np.float64)
        if mode.startswith("I;16"):
            top = 65535.0
        else:
            peak = float(data.max()) if data.size else 0.0
            top = 1.0 if peak <= 1 else 255.0 if peak <= 255 else 65535.0 if peak <= 65535 else peak
        gray = np.clip(data / top * 255, 0, 255).round().astype(np.uint8)
        return Image.fromarray(gray, "L").convert("RGB")
    if mode in ("RGBA", "LA", "PA", "RGBa", "La") or (mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(white, rgba).convert("RGB")
    return image.convert("RGB")


def load_models():
    manifest = json.loads((ROOT / "models/manifest.json").read_text())
    nets = {}
    torch.set_num_threads(2)
    for name in NAMES:
        spec = manifest["models"][name]
        buffer = io.BytesIO()
        for part in spec["parts"]:
            buffer.write((ROOT / "models" / part).read_bytes())
        if hashlib.sha256(buffer.getbuffer()).hexdigest() != spec["sha256"]:
            raise ValueError(f"{name} weight file is incomplete.")
        buffer.seek(0)
        nets[name] = torch.jit.load(buffer, map_location="cpu").eval()
    return nets, manifest["steps"]


def png(tensor):
    if tensor.shape != (1, 3, 256, 256) or not torch.isfinite(tensor).all():
        raise ValueError("Unexpected model output.")
    array = tensor[0].clamp(0, 1).permute(1, 2, 0).mul(255).round().byte().numpy()
    out = io.BytesIO()
    Image.fromarray(array).save(out, format="PNG")
    return out.getvalue()


@torch.inference_mode()
def reconstruct(image, bundle, seed=SEED):
    nets, steps = bundle
    if image.size != (64, 64):
        raise ValueError("Choose a 64 × 64 pixel crop.")
    array = np.asarray(image.convert("RGB"), dtype=np.float32) / 255
    lr = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).contiguous()
    with LOCK:
        results = {name: png(nets[name](lr)) for name in ("SRGAN", "SwinIR")}
        cond = F.interpolate(lr, scale_factor=4, mode="bicubic", align_corners=False).clamp(0, 1)
        x = torch.randn(cond.shape, generator=torch.Generator().manual_seed(seed))
        for t, a, s, ap, sp in steps:
            v = nets["SR3"](x, cond, torch.tensor([t], dtype=torch.long))
            x0 = a*x - s*v
            x = ap*x0 + sp*(s*x + a*v)
        results["SR3"] = png(cond + x0/4.0)
    return results
