"""Auxiliary thin-vessel losses.

``auxiliary`` returns the unweighted auxiliary term of one loss; the caller adds ``WEIGHTS[name] * auxiliary(...)``
to the standard Dice plus cross-entropy loss.

``packed`` is one integer crop target that carries three nested layers through cropping, flipping and rotation:
``reference + fine + 4 * skeleton`` with ``fine`` and ``skeleton`` inside ``reference``, so its values are 0, 1, 2,
5 and 6. ``reference`` is the vessel label, ``fine`` its thin-vessel centreline pixels and ``skeleton`` the widened
skeleton that Skeleton Recall is computed on.
"""

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

LOSSES = ("thin", "cldice", "skelrecall")
WEIGHTS = {"thin": 0.1, "cldice": 1.0, "skelrecall": 1.0}
SKELETON_CODE = 4
ITERATIONS = 10
SMOOTH = 1.0


def pack(reference, fine, skeleton):
    """Return the uint8 crop target ``reference + fine + 4 * skeleton`` from three boolean arrays."""
    reference, fine, skeleton = (np.asarray(a) for a in (reference, fine, skeleton))
    if not (reference.dtype == fine.dtype == skeleton.dtype == np.bool_) or not (reference.shape == fine.shape == skeleton.shape):
        raise ValueError("The three layers must be boolean arrays of one shape")
    if np.any(fine & ~reference) or np.any(skeleton & ~reference):
        raise ValueError("The fine and skeleton layers must lie inside the reference")
    return reference.astype(np.uint8) + fine.astype(np.uint8) + np.uint8(SKELETON_CODE) * skeleton.astype(np.uint8)


def unpack(packed: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Return boolean (reference, fine, skeleton) tensors of an integer packed target, with arithmetic only."""
    if not isinstance(packed, Tensor) or packed.is_floating_point() or packed.dtype == torch.bool:
        raise TypeError("packed must be an integer tensor")
    skeleton = packed >= SKELETON_CODE
    base = packed - SKELETON_CODE * skeleton.to(packed.dtype)
    if bool(((base < 0) | (base > 2)).any()):
        raise ValueError("packed holds values outside 0, 1, 2, 5, 6")
    return base > 0, base == 2, skeleton


def _softplus_recall(logits: Tensor, mask: Tensor) -> Tensor:
    """Mean softplus(-margin) over the masked pixels; zero (still attached to the graph) when the mask is empty."""
    selected = logits.permute(0, 2, 3, 1)[mask]
    if selected.shape[0]:
        native = selected.dtype
        selected = selected.to(torch.float32 if native == torch.float16 else native)
        margin = selected[:, 1] - selected[:, 0]
        return F.softplus(-margin).mean().to(native)
    return selected.sum()


def _zero(logits: Tensor) -> Tensor:
    return logits[:, :0].sum()


def _erode(image: Tensor) -> Tensor:
    return torch.minimum(-F.max_pool2d(-image, (3, 1), (1, 1), (1, 0)), -F.max_pool2d(-image, (1, 3), (1, 1), (0, 1)))


def _dilate(image: Tensor) -> Tensor:
    return F.max_pool2d(image, (3, 3), (1, 1), (1, 1))


def _open(image: Tensor) -> Tensor:
    return _dilate(_erode(image))


def soft_skeleton(image: Tensor, iterations: int = ITERATIONS) -> Tensor:
    """The reference soft skeleton of Shit et al. (2021) for (B, 1, H, W) images."""
    skeleton = F.relu(image - _open(image))
    for _ in range(iterations):
        image = _erode(image)
        delta = F.relu(image - _open(image))
        skeleton = skeleton + F.relu(delta - skeleton * delta)
    return skeleton


def _cldice(logits: Tensor, reference: Tensor) -> Tensor:
    if not bool(reference.any()):
        return _zero(logits)
    probability = logits.to(torch.float32).softmax(dim=1)[:, 1:2]
    truth = reference[:, None].to(torch.float32)
    skeleton_p, skeleton_y = soft_skeleton(probability), soft_skeleton(truth)
    precision = ((skeleton_p * truth).sum() + SMOOTH) / (skeleton_p.sum() + SMOOTH)
    sensitivity = ((skeleton_y * probability).sum() + SMOOTH) / (skeleton_y.sum() + SMOOTH)
    return 1.0 - 2.0 * precision * sensitivity / (precision + sensitivity)


def _skeleton_recall(logits: Tensor, skeleton: Tensor) -> Tensor:
    if not bool(skeleton.any()):
        return _zero(logits)
    probability = logits.to(torch.float32).softmax(dim=1)[:, 1]
    target = skeleton.to(torch.float32)
    return 1.0 - ((probability * target).sum() + SMOOTH) / (target.sum() + SMOOTH)


def auxiliary(name: str, logits: Tensor, packed: Tensor) -> Tensor:
    """Unweighted auxiliary loss ``name`` for logits (B, 2, H, W) and a packed integer target (B, H, W)."""
    if name not in LOSSES:
        raise ValueError(f"Unknown loss {name!r}")
    if not isinstance(logits, Tensor) or logits.ndim != 4 or logits.shape[1] != 2 or not logits.is_floating_point():
        raise ValueError("logits must be a floating-point (B, 2, H, W) tensor")
    if packed.shape != (logits.shape[0], *logits.shape[2:]) or packed.device != logits.device:
        raise ValueError("packed must match the logits' batch and spatial shape and device")
    reference, fine, skeleton = unpack(packed)
    if name == "thin":
        return _softplus_recall(logits, fine)
    if name == "cldice":
        return _cldice(logits, reference)
    return _skeleton_recall(logits, skeleton)
