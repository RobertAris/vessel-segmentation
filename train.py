"""Train the two liver vessel networks of one input normalisation, starting from a VSS-Net trained on cerebral DSA.

    python train.py --frames IMAGES --init PARENT.pt --normalise image|field --out WEIGHTS [--seed 3101] [--device auto|mps|cuda|cpu]

IMAGES holds pairs NAME.npy (uint8 image, dark vessels) and NAME_mask.npy (boolean label), used in sorted order of
NAME. The image is the one the label was traced on: a single frame or the minimum-intensity projection of the run
(segment.minip, then segment.to_uint8). --normalise image scales each image by its own mean and standard deviation,
field does so inside the exposed field only. The call writes thin-site.pt and anchored.pt (image) or thin-site-r.pt
and anchored-r.pt (field) into --out. segment.py needs all four, so run it twice.

Updates are numbered 1 to 2800, and the crops of an update depend only on the seed and that number.
  1-1600      standard loss (Dice plus cross-entropy), done once and shared by the two networks
  1601-2800   each network with its own extra term:
              thin-site  0.1 x mean softplus(-margin) over the thin-vessel centreline pixels of the label
              anchored   1.0 x Skeleton Recall on logits passed through the area anchor (training/area_anchor.py)
The optimiser (AdamW, learning rate 5e-5, weight decay 0.01, batch 64) is started fresh at updates 801, 1601, 2001
and 2401. The final weights are saved as they are.
"""
import argparse
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi
from skimage.morphology import dilation, skeletonize

from model.vss_net import VSS_Net
from training import area_anchor, losses

ARCHITECTURE = dict(input_reduce="min", num_classes=2, num_channels=1, feature_scale=2, dropout=0.2, fuse=True, out_ave=True)
CROP, BATCH = 64, 64
LEARNING_RATE, WEIGHT_DECAY = 5e-5, 0.01
STD_FLOOR = np.float32(1 / 255)
BLOCK = 2000          # saturated regions of at least this many pixels lie outside the exposed field
THIN_WIDTH = 4.0      # a centreline pixel is thin when the local vessel width is below 4 pixels ...
THIN_MARGIN = 0.75    # ... by more than this margin
JUNCTION_MIN_RADIUS = 2.0
STANDARD = ((0, 800), (800, 800))                 # standard-loss phases: (updates done before, updates in the phase)
OWN = ((1600, 400), (2000, 400), (2400, 400))     # phases on each network's own loss
LOSSES = ("thin-site", "anchored")
SUFFIX = {"image": "", "field": "-r"}             # file name ending of the networks of each normalisation


# ---- input and label preparation ------------------------------------------------------------------------------

def normalise(image, field=None):
    """Zero mean, unit standard deviation over the whole frame, or inside ``field`` (outside it the value is 0)."""
    values = image.astype(np.float32) / np.float32(255)
    if field is None:
        return (values - values.mean()) / max(values.std(ddof=0), STD_FLOOR)
    inside = values[field]
    out = (values - inside.mean()) / max(float(inside.std()), 0.01)
    out[~field] = 0
    return np.ascontiguousarray(out, dtype=np.float32)


def exposed_field(image):
    """True outside large saturated regions (pure black or pure white areas of at least BLOCK connected pixels)."""
    outside = np.zeros(image.shape, bool)
    for value in (0, 255):
        regions, count = ndi.label(image == value, structure=np.ones((3, 3)))
        if count:
            big = np.bincount(regions.ravel()) >= BLOCK
            big[0] = False
            outside |= big[regions]
    return ~outside


def thin_centreline(label):
    """Skeleton pixels of the label whose local width (twice the distance to the background) is below 4 pixels.

    Pixels near a junction or near the frame edge are left out, because the width is not reliable there.
    """
    distance = ndi.distance_transform_edt(np.pad(label, 1))[1:-1, 1:-1]
    skeleton = skeletonize(label)
    # Junctions: skeleton pixels where three or more separate runs of neighbours leave the 8-neighbour ring.
    padded = np.pad(skeleton, 1)
    height, width = skeleton.shape
    ring = [padded[1 + dy:1 + dy + height, 1 + dx:1 + dx + width]
            for dy, dx in [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]]
    junction = skeleton & (sum((~ring[i]) & ring[(i + 1) % 8] for i in range(8)) >= 3)
    unreliable = np.zeros(label.shape, bool)
    if junction.any():
        to_junction, nearest = ndi.distance_transform_edt(~junction, return_indices=True)
        unreliable |= to_junction <= np.maximum(JUNCTION_MIN_RADIUS, distance[tuple(nearest)])
    # A skeleton pixel closer to the frame edge than the vessel is wide: the vessel is cut off there.
    yy, xx = np.indices(label.shape)
    edge = np.minimum.reduce([yy + 1, xx + 1, label.shape[0] - yy, label.shape[1] - xx])
    cut = skeleton & (edge <= distance)
    if cut.any():
        to_cut, nearest = ndi.distance_transform_edt(~cut, return_indices=True)
        unreliable |= to_cut <= np.maximum(1.0, distance[tuple(nearest)])
    width = (2.0 * distance).astype(np.float32)
    return skeleton & ~(unreliable & label) & (width < THIN_WIDTH) & (np.abs(width - THIN_WIDTH) > THIN_MARGIN)


def skeleton_target(label):
    """Skeleton of the label, grown by two pixels (cross footprint) and kept inside the label."""
    return (dilation(dilation(skeletonize(label).astype(np.uint8))) > 0) & label


def make_rows(frames, labels, mode):
    """One row per frame: the normalised image and the label packed as three layers (vessel, thin, skeleton)."""
    rows = []
    for image, label in zip(frames, labels):
        field = exposed_field(image) if mode == "field" else None
        packed = losses.pack(label, thin_centreline(label), skeleton_target(label))
        rows.append(dict(image=normalise(image, field), target=packed))
    return rows


def load_folder(folder):
    """Frames, labels and names from NAME.npy / NAME_mask.npy pairs, in sorted order of NAME."""
    names = sorted(p.stem for p in Path(folder).glob("*.npy") if not p.stem.endswith("_mask"))
    frames = [np.load(Path(folder) / f"{n}.npy") for n in names]
    labels = [np.load(Path(folder) / f"{n}_mask.npy") for n in names]
    for n, image, label in zip(names, frames, labels):
        if image.dtype != np.uint8 or label.dtype != np.bool_ or image.shape != label.shape or image.ndim != 2:
            raise SystemExit(f"{n}: a 2-D uint8 frame and a boolean label of the same shape are required")
    return names, frames, labels


# ---- crop sampler and update ----------------------------------------------------------------------------------

def crop_batch(rows, seed, update, batch, device):
    """Random crops with random flips and 90-degree turns; fixed by (seed, update number) alone."""
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, update])))
    images, targets = [], []
    for index in rng.integers(len(rows), size=batch):
        image, target = rows[index]["image"], rows[index]["target"]
        y, x = (rng.integers(0, size - CROP + 1) for size in image.shape)
        ys = slice(None, None, int(rng.choice((-1, 1))))
        xs = slice(None, None, int(rng.choice((-1, 1))))
        turns = int(rng.integers(4))
        images.append(np.rot90(image[y:y + CROP, x:x + CROP][ys, xs], turns))
        targets.append(np.rot90(target[y:y + CROP, x:x + CROP][ys, xs], turns))
    return (torch.from_numpy(np.stack(images)).to(device),
            torch.from_numpy(np.stack(targets)).to(device=device, dtype=torch.long))


def dice_ce_loss(logits, labels):
    """Cross-entropy minus the soft Dice coefficient of the vessel probability."""
    probability = logits.softmax(dim=1)[:, 1]
    target = labels.to(probability.dtype)
    tp = (probability * target).sum()
    fp = (probability * (1 - target)).sum()
    fn = ((1 - probability) * target).sum()
    dice = (2 * tp + 1e-5) / (2 * tp + fp + fn + 1e-5 + 1e-8)
    return F.cross_entropy(logits, labels) - dice


def update_step(model, optimizer, rows, loss, seed, update, device):
    """One optimiser update. ``loss`` is "standard", "thin-site" or "anchored". Returns the Dice-CE value."""
    image, packed = crop_batch(rows, seed, update, BATCH, device)
    optimizer.zero_grad(set_to_none=True)
    logits = model(image[:, None, None])
    vessel = losses.unpack(packed)[0]
    # The auxiliary term is built before the standard loss: the order in which the two gradients reach the logits
    # decides the rounding of their sum, and so the exact weights after an update.
    extra = 0.0
    if loss == "thin-site":
        extra = losses.WEIGHTS["thin"] * losses.auxiliary("thin", logits, packed)
    elif loss == "anchored":
        extra = losses.WEIGHTS["skelrecall"] * losses.auxiliary("skelrecall", area_anchor.anchor(logits), packed)
    standard = dice_ce_loss(logits, vessel.long())
    total = standard + extra
    if not torch.isfinite(total):
        raise SystemExit("The loss is not finite")
    total.backward()
    optimizer.step()
    return float(standard.detach())


def run_phase(state, rows, loss, first, updates, seed, device):
    """``updates`` updates from ``state`` (numbered first+1, first+2, ...), with a new model and optimiser."""
    torch.manual_seed(seed)
    model = VSS_Net(**ARCHITECTURE)
    model.load_state_dict(state, strict=True)
    model.to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY,
                                  betas=(0.9, 0.999), eps=1e-8, foreach=False, fused=False)
    history = [update_step(model, optimizer, rows, loss, seed, first + n, device) for n in range(1, updates + 1)]
    return {k: v.detach().cpu() for k, v in model.state_dict().items()}, history


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--frames", required=True)
    parser.add_argument("--init", required=True, help="pre-trained network (.pt with a 'model' entry)")
    parser.add_argument("--normalise", required=True, choices=["image", "field"])
    parser.add_argument("--seed", type=int, default=3101)
    parser.add_argument("--device", default="auto", choices=["auto", "mps", "cuda", "cpu"])
    parser.add_argument("--out", required=True, help="folder for the two networks")
    args = parser.parse_args()
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    device = torch.device(device)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)

    Path(args.out).mkdir(parents=True, exist_ok=True)
    _, frames, labels = load_folder(args.frames)
    rows = make_rows(frames, labels, args.normalise)
    state = torch.load(args.init, map_location="cpu", weights_only=True)["model"]
    for done, updates in STANDARD:
        state, history = run_phase(state, rows, "standard", done, updates, args.seed, device)
        print(f"standard loss, updates {done + 1}-{done + updates}: Dice-CE of the last update {history[-1]:.4f}", flush=True)
    for loss in LOSSES:
        net = state
        for done, updates in OWN:
            net, history = run_phase(net, rows, loss, done, updates, args.seed, device)
            print(f"{loss}, updates {done + 1}-{done + updates}: Dice-CE of the last update {history[-1]:.4f}", flush=True)
        torch.save(dict(model=net, seed=args.seed), Path(args.out) / f"{loss}{SUFFIX[args.normalise]}.pt")


if __name__ == "__main__":
    main()
