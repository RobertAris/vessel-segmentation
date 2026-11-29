"""Segment the vessels in a liver DSA run.

    python segment.py RUN.npy OUT.npy --weights DIR [--high 0.95] [--low 0.55] [--device auto|mps|cuda|cpu] [--png PATH]

RUN.npy is a run (frames x 1024 x 1024) or one 1024 x 1024 image with dark vessels, as uint8, uint16 or int16.
A run is reduced to its minimum-intensity projection. 16-bit images are mapped to 8 bit with their own display
window (0.5th to 99.5th percentile). OUT.npy receives the boolean vessel mask. DIR holds thin-site.pt, anchored.pt,
thin-site-r.pt and anchored-r.pt.

Each network reads 64 x 64 windows (stride 32) at four image sizes, and the four maps are combined by the pixel-wise
maximum. The maps of the four networks are averaged and set to zero outside the exposed field. The mask starts from
pixels with a probability of at least --high, grows through connected pixels of at least --low and keeps the largest
piece and the pieces within 20 pixels of it. --high 0.9 --low 0.4 marks more.

The exposed field treats every region of 2000 or more pixels of value 0 or 255 as shutter. Do not use the script
unchanged on images in which vessels saturate to pure black over large areas.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage as ndi

from model.vss_net import VSS_Net

SIZE = 1024
SCALES = (2.0, 1.0, 0.5, 0.25)           # image scale factors
TILE, STRIDE, BATCH = 64, 32, 96
FIELD_MARGIN, BLOCK = 8, 2000            # margin inside the field; smallest saturated region counted as shutter
HIGH, LOW, GAP = 0.95, 0.55, 20          # output rule: default thresholds, gap in pixels
EIGHT = np.ones((3, 3))                  # 8-connectivity
# (name, normalised inside the exposed field?), in the order the maps are summed
FOUR = [("thin-site", False), ("anchored", False), ("thin-site-r", True), ("anchored-r", True)]


def minip(run):
    """Minimum over the frames of a run (frames x height x width), in the units of the run."""
    return np.ascontiguousarray(run.min(axis=0))


def to_uint8(frame):
    """Image as uint8; 16-bit images use their own display window."""
    if frame.dtype == np.uint8:
        return frame
    if frame.dtype not in (np.uint16, np.int16):
        raise ValueError("Frame must be uint8, uint16 or int16")
    if frame.min() == frame.max():
        raise ValueError("Frame has constant intensity")
    low, high = np.percentile(frame.astype(np.float64), (0.5, 99.5), method="linear").astype(np.float32)
    if low == high:
        low, high = np.float32(frame.min()), np.float32(frame.max())
    values = frame.astype(np.float32)
    values -= low
    values /= high - low
    np.clip(values, np.float32(0), np.float32(1), out=values)
    values *= np.float32(255)
    return np.rint(values).astype(np.uint8)


def exposed_field(image):
    """True where the image is not part of a large saturated region (shutter, collimation)."""
    outside = np.zeros(image.shape, bool)
    for value in (0, 255):
        labels, n = ndi.label(image == value, structure=EIGHT)
        if n:
            big = np.bincount(labels.ravel()) >= BLOCK
            big[0] = False
            outside |= big[labels]
    return ~outside


def eroded(field, margin):
    inner = np.zeros_like(field)
    inner[margin:-margin, margin:-margin] = True
    return ndi.binary_erosion(field, iterations=margin, border_value=1) & inner


def blocks(a, k):
    """Mean over k x k blocks."""
    h, w = a.shape
    return a.reshape(h // k, k, w // k, k).astype(np.float32).mean(axis=(1, 3))


def bilinear(a, k):
    t = torch.from_numpy(np.ascontiguousarray(a).astype(np.float32))[None, None]
    return torch.nn.functional.interpolate(t, scale_factor=k, mode="bilinear", align_corners=False)[0, 0].numpy()


def resize(image, scale):
    """uint8 image at the given scale: block mean to shrink, bilinear to enlarge."""
    if scale == 1:
        return np.ascontiguousarray(image)
    if scale < 1:
        return np.rint(blocks(image, round(1 / scale))).astype(np.uint8)
    return np.clip(np.rint(bilinear(image, int(scale))), 0, 255).astype(np.uint8)


def resize_field(field, scale):
    """Field mask at the given scale. A shrunk block is inside only if all of it is; an enlarged mask loses its
    outermost pixel, which is blended with the border."""
    if scale == 1:
        return field
    if scale < 1:
        return blocks(field, round(1 / scale)) >= 1 - 1e-6
    k = int(scale)
    mask = np.repeat(np.repeat(field, k, axis=0), k, axis=1)
    return ndi.binary_erosion(mask, structure=np.ones((3, 3), bool), border_value=1)


def to_full(prob, scale):
    """Map predicted at the given scale, brought back to the full grid."""
    if scale > 1:
        return blocks(prob, int(scale))
    if scale < 1:
        return bilinear(prob, round(1 / scale))
    return prob.astype(np.float32)


def normalize(image, field=None):
    """Zero mean, unit standard deviation: over the whole image, or inside the field only (0 outside it)."""
    v = image.astype(np.float32) / np.float32(255)
    if field is None:
        return (v - v.mean()) / max(v.std(), np.float32(1 / 255))
    inside = v[field]
    out = (v - inside.mean()) / max(float(inside.std()), 0.01)
    out[~field] = 0
    return np.ascontiguousarray(out, dtype=np.float32)


def tiled(net, norm, dev):
    """Mean vessel probability over all 64 x 64 windows (stride 32) covering each pixel."""
    h, w = norm.shape
    spots = [(y, x) for y in range(0, h - TILE + 1, STRIDE) for x in range(0, w - TILE + 1, STRIDE)]
    total, count = np.zeros((h, w)), np.zeros((h, w))
    with torch.inference_mode():
        for start in range(0, len(spots), BATCH):
            window = spots[start:start + BATCH]
            tiles = np.stack([norm[y:y + TILE, x:x + TILE] for y, x in window]).astype(np.float32)
            logits = net(torch.from_numpy(tiles).to(dev)[:, None, None])        # (batch, 2, 64, 64)
            scores = logits.softmax(dim=1)[:, 1].float().cpu().numpy()
            for (y, x), score in zip(window, scores):
                total[y:y + TILE, x:x + TILE] += score
                count[y:y + TILE, x:x + TILE] += 1
    return (total / count).astype(np.float32)


def load_net(path, dev):
    net = VSS_Net(input_reduce="min", num_classes=2, num_channels=1, feature_scale=2, dropout=0.2, fuse=True, out_ave=True)
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model"], strict=True)
    return net.to(dev).eval()


def tree(p, high=HIGH, low=LOW):
    """Seeds at ``high``, grown through connected pixels >= ``low``; keep the largest piece and pieces linked to
    it across gaps of up to GAP pixels."""
    if not (p > 0).any():
        return np.zeros(p.shape, bool)
    seed = high if (p >= high).any() else 0.8 * float(p.max())      # fallback when nothing reaches high
    labels, n = ndi.label(p >= min(low, seed), structure=EIGHT)
    keep = np.zeros(n + 1, bool)
    keep[np.unique(labels[p >= seed])] = True
    keep[0] = False
    grown = keep[labels]
    if not grown.any():
        return grown
    pieces, _ = ndi.label(grown, structure=EIGHT)
    largest = pieces == (int(np.argmax(np.bincount(pieces.ravel())[1:])) + 1)
    linked, _ = ndi.label(ndi.distance_transform_edt(~grown) <= GAP / 2, structure=EIGHT)
    return grown & (linked == linked[largest][0])


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def segment(run, weights_dir, device="auto", high=HIGH, low=LOW):
    """Return (mask, probability) for a run (frames x 1024 x 1024) or one 1024 x 1024 image: a bool mask and the
    float32 probability map."""
    run = np.asarray(run)
    image = to_uint8(minip(run) if run.ndim == 3 else run)
    if image.shape != (SIZE, SIZE):
        raise ValueError(f"Expected a run of {SIZE} x {SIZE} frames or one {SIZE} x {SIZE} image")
    dev = pick_device(device)
    field = exposed_field(image)
    total = 0
    for name, in_field in FOUR:
        net = load_net(Path(weights_dir) / f"{name}.pt", dev)
        maps = []
        for scale in SCALES:
            small = resize(image, scale)
            norm = normalize(small, resize_field(field, scale)) if in_field else normalize(small)
            maps.append(to_full(tiled(net, norm, dev), scale))
        total = total + np.max(maps, axis=0)                              # the four sizes: pixel-wise maximum
    prob = (total / len(FOUR)).astype(np.float32) * eroded(field, FIELD_MARGIN)
    return tree(prob, high, low), prob


def main():
    ap = argparse.ArgumentParser(description="Segment the vessels in a liver DSA run.")
    ap.add_argument("run", help=".npy file with a run (frames x 1024 x 1024) or one 1024 x 1024 image")
    ap.add_argument("out", help=".npy file for the boolean vessel mask")
    ap.add_argument("--weights", required=True, help="folder with the network weights (.pt)")
    ap.add_argument("--high", type=float, default=HIGH, help="start threshold of the output rule")
    ap.add_argument("--low", type=float, default=LOW, help="growth threshold of the output rule, at most --high")
    ap.add_argument("--device", default="auto", choices=("auto", "mps", "cuda", "cpu"))
    ap.add_argument("--png", help="also save the mask as a black-and-white PNG")
    args = ap.parse_args()
    if not 0 < args.low <= args.high <= 1:
        ap.error("the thresholds must satisfy 0 < low <= high <= 1")
    start = time.time()
    mask, _ = segment(np.load(args.run), args.weights, args.device, args.high, args.low)
    np.save(args.out, mask)
    if args.png:
        from PIL import Image
        Image.fromarray(mask.astype(np.uint8) * 255).save(args.png)
    print(f"vessel pixels: {int(mask.sum())}  seconds: {time.time() - start:.1f}")


if __name__ == "__main__":
    main()
