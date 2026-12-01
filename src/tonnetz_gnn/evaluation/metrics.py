"""Joint root-and-type accuracy, top-three accuracy and log loss."""

import torch
from torch.nn import functional


def prediction_metrics(logits: torch.Tensor, targets: torch.Tensor) -> dict[str, float]:
    top_three = logits.topk(min(3, logits.size(1)), dim=1).indices
    return {
        "accuracy": (logits.argmax(dim=1) == targets).float().mean().item(),
        "top3_accuracy": (top_three == targets[:, None]).any(dim=1).float().mean().item(),
        "log_loss": functional.cross_entropy(logits, targets).item(),
    }
