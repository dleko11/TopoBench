"""Summed per-node counts give exactly TopoBench's metrics (torchmetrics)."""

import pytest
import torch

from topobench.distributed.metrics import (
    metric_counts,
    metric_from_counts,
    metric_value,
)


def _logits(rows, columns, seed):
    generator = torch.Generator().manual_seed(seed)
    logits = torch.randn(rows, columns, generator=generator) * 3
    # Logits at and around the 0.5 threshold, where rounding could differ.
    tiny = torch.rand(rows, columns, generator=generator) < 0.1
    logits[tiny] = torch.randn(int(tiny.sum()), generator=generator) * 1e-7
    logits[torch.rand(rows, columns, generator=generator) < 0.05] = 0.0
    return logits


def _split_sum(name, logits, labels, parts):
    """Counts summed over row chunks, as processes would all-reduce them."""
    chunks = torch.tensor_split(torch.arange(logits.size(0)), parts)
    return sum(metric_counts(name, logits[c], labels[c]) for c in chunks)


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("density", [0.02, 0.3, 0.8])
def test_f1_micro_counts_match_torchmetrics(seed, density):
    logits = _logits(257, 17, seed)
    generator = torch.Generator().manual_seed(100 + seed)
    labels = (torch.rand(257, 17, generator=generator) < density).float()
    expected = metric_value("f1_micro", logits, labels, 17)
    for parts in (1, 3, 7):
        counts = _split_sum("f1_micro", logits, labels, parts)
        assert metric_from_counts("f1_micro", counts) == pytest.approx(
            expected, rel=0, abs=1e-7
        )


@pytest.mark.parametrize("seed", range(5))
def test_accuracy_counts_match_torchmetrics(seed):
    logits = _logits(301, 9, seed)
    logits[::7] = 0.0  # ties: argmax picks the first class, as torchmetrics
    generator = torch.Generator().manual_seed(200 + seed)
    labels = torch.randint(0, 9, (301,), generator=generator)
    expected = metric_value("accuracy", logits, labels, 9)
    for parts in (1, 4):
        counts = _split_sum("accuracy", logits, labels, parts)
        assert metric_from_counts("accuracy", counts) == pytest.approx(
            expected, rel=0, abs=1e-7
        )


def test_empty_splits_score_zero():
    empty = torch.empty(0, 5)
    assert (
        metric_from_counts(
            "f1_micro", metric_counts("f1_micro", empty, torch.empty(0, 5))
        )
        == 0.0
    )
    counts = metric_counts("accuracy", empty, torch.empty(0, dtype=torch.long))
    assert metric_from_counts("accuracy", counts) == 0.0


def test_auroc_is_not_countable():
    with pytest.raises(ValueError):
        metric_counts("auroc", torch.zeros(2, 2), torch.zeros(2))
