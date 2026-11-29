"""Area anchor: a parameter-free layer between two-class logits and an auxiliary loss.

An auxiliary loss that rewards recall can lower itself by raising every logit, which calls more pixels without
changing their order. The anchor removes that route. Per image it shifts the foreground logit by a scalar ``tau``
defined by

    sum_j sigmoid(margin_j - tau) = A,        margin = foreground logit - background logit,

where ``A`` is the image's own current soft called area, held constant. At the current logits ``tau`` is zero, so the
returned logits equal the input and every loss value is unchanged. Differentiating through ``tau`` (one Newton step
from zero, which is the exact implicit derivative) changes the gradient of a loss ``L`` of the anchored logits from
``g_j`` to

    g_j - w_j * sum_i g_i,        w_j = s_j (1 - s_j) / sum_i s_i (1 - s_i),        s = sigmoid(margin),

per image. The gradient then sums to zero over the image: a uniform shift of the logits no longer changes the loss,
and the loss is evaluated as if the soft called area were fixed. The segmentation loss is meant to read the raw
logits; inference is unchanged.
"""
import torch
from torch import Tensor

EPS = 1e-6


def anchor(logits: Tensor) -> Tensor:
    """Logits (B, 2, H, W) with unchanged values whose foreground channel carries the area-anchor gradient."""
    if not isinstance(logits, Tensor) or logits.ndim != 4 or logits.shape[1] != 2 or not logits.is_floating_point():
        raise ValueError("logits must be a floating-point (B, 2, H, W) tensor")
    native = logits.dtype
    margin = (logits[:, 1] - logits[:, 0]).to(torch.float32 if native == torch.float16 else native)
    probability = torch.sigmoid(margin)
    area = probability.sum(dim=(1, 2))
    slope = (probability * (1 - probability)).sum(dim=(1, 2)).detach().clamp_min(EPS)
    tau = ((area - area.detach()) / slope).to(native)  # zero in value; d tau / d margin_j = w_j
    return torch.stack((logits[:, 0], logits[:, 1] - tau[:, None, None]), dim=1)
