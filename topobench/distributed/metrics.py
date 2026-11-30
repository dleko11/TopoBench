"""Evaluation metrics that partitioned runs can sum instead of gather.

Accuracy and multilabel F1-micro are ratios of counts over nodes, so each
process counts its own nodes and one all-reduce of the counts gives exactly
the metric TopoBench computes on all predictions (torchmetrics,
``multiclass_accuracy(average="micro")`` and
``multilabel_f1_score(sigmoid(logits), average="micro")`` with threshold
0.5). AUROC is not a sum of per-node terms and keeps the gather path.
"""

from __future__ import annotations

import torch
from torchmetrics.functional.classification import (
    multiclass_accuracy,
    multiclass_auroc,
    multilabel_f1_score,
)

COUNTABLE = ("accuracy", "f1_micro")


def metric_value(name: str, logits, labels, num_classes: int) -> float:
    """Compute the paper's metric on all predictions (TopoBench evaluator).

    Parameters
    ----------
    name : {"accuracy", "auroc", "f1_micro"}
        Metric.
    logits : torch.Tensor
        Logits of the scored nodes.
    labels : torch.Tensor
        Class indices, or a 0/1 label matrix for ``f1_micro``.
    num_classes : int
        Number of classes or labels.

    Returns
    -------
    float
        The metric.
    """
    logits, labels = logits.float().cpu(), labels.cpu()
    if name == "f1_micro":  # TopoBench: multilabel F1 on sigmoid outputs
        return float(
            multilabel_f1_score(
                logits.sigmoid(),
                labels.long(),
                num_labels=num_classes,
                average="micro",
            )
        )
    if name == "auroc":
        return float(
            multiclass_auroc(logits, labels, num_classes, average="macro")
        )
    return float(
        multiclass_accuracy(logits, labels, num_classes, average="micro")
    )


def metric_counts(name: str, logits, labels) -> torch.Tensor:
    """Counts whose sum over any split of the nodes gives the metric.

    Parameters
    ----------
    name : {"accuracy", "f1_micro"}
        Metric.
    logits : torch.Tensor
        Logits of the scored nodes (any device).
    labels : torch.Tensor
        Class indices, or a 0/1 label matrix for ``f1_micro``.

    Returns
    -------
    torch.Tensor
        int64 counts on the logits' device: ``(correct, total)`` for
        accuracy, ``(tp, fp, fn)`` for F1-micro.
    """
    if name == "f1_micro":
        # Same thresholding as torchmetrics: sigmoid in float32, then > 0.5.
        predicted = logits.float().sigmoid() > 0.5
        positive = labels.long() == 1
        return torch.stack(
            [
                (predicted & positive).sum(),
                (predicted & ~positive).sum(),
                (~predicted & positive).sum(),
            ]
        ).long()
    if name == "accuracy":
        correct = (logits.argmax(dim=1) == labels).sum()
        total = torch.tensor(labels.numel(), device=logits.device)
        return torch.stack([correct, total]).long()
    raise ValueError(f"{name!r} is not a sum of per-node counts.")


def metric_from_counts(name: str, counts: torch.Tensor) -> float:
    """Turn summed counts into the metric (0 when nothing was counted).

    Parameters
    ----------
    name : {"accuracy", "f1_micro"}
        Metric.
    counts : torch.Tensor
        Summed output of ``metric_counts``.

    Returns
    -------
    float
        The metric.
    """
    counts = counts.double().cpu()
    if name == "f1_micro":
        tp, fp, fn = counts.tolist()
        denominator = 2 * tp + fp + fn
        return 2 * tp / denominator if denominator else 0.0
    correct, total = counts.tolist()
    return correct / total if total else 0.0
