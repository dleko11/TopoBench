"""GPU memory tools: host parking, activation offload, managed memory.

Each must leave the computation bit-identical. The parking, offload and
managed-memory tests need CUDA.
"""

import os
import shutil
import subprocess
import sys
import textwrap

import pytest
import torch

from topobench.distributed.offload import OffloadActivations
from topobench.distributed.residency import HostParking, Residency
from topobench.distributed.scn import linear_of_concat, relu_dropout

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


class _Holder:
    """Stands in for a runner: tensors in attributes, lists, tuples, dicts."""

    def __init__(self, device):
        self.matrix = torch.randn(64, 32, device=device)
        self.alias = self.matrix  # reachable twice, moved once
        self.pairs = [(torch.arange(5, device=device), torch.ones(3))]
        self.table = {"cells": torch.randint(0, 9, (7, 3), device=device)}
        self.model = torch.nn.Linear(4, 4).to(device)  # never moved


@cuda
def test_parking_round_trip_is_exact():
    device = torch.device("cuda")
    holder = _Holder(device)
    before = {
        "matrix": holder.matrix.clone(),
        "pair": holder.pairs[0][0].clone(),
        "cells": holder.table["cells"].clone(),
    }
    weight = holder.model.weight
    parking = HostParking(holder)
    freed = parking.park()
    assert freed == sum(t.numel() * t.element_size() for t in before.values())
    assert holder.matrix.device.type == "cpu" and holder.matrix.is_pinned()
    assert holder.alias is holder.matrix
    assert holder.pairs[0][1].device.type == "cpu"  # host tensor untouched
    assert holder.model.weight is weight and weight.is_cuda
    parking.unpark()
    assert holder.matrix.is_cuda and holder.alias is holder.matrix
    assert torch.equal(holder.matrix, before["matrix"])
    assert torch.equal(holder.pairs[0][0], before["pair"])
    assert torch.equal(holder.table["cells"], before["cells"])
    # A second park reuses the host copies; a new tensor is copied.
    holder.extra = torch.full((3,), 2.0, device=device)
    parking.park()
    parking.unpark()
    assert torch.equal(holder.matrix, before["matrix"])
    assert torch.equal(holder.extra, torch.full((3,), 2.0, device=device))


@cuda
def test_residency_keeps_one_runner_on_gpu():
    device = torch.device("cuda")
    first, second = _Holder(device), _Holder(device)
    residency = Residency()
    residency.add("eval", first)
    residency.add("train", second)
    residency.use("train")
    assert second.matrix.is_cuda and not first.matrix.is_cuda
    residency.use("eval")
    assert first.matrix.is_cuda and not second.matrix.is_cuda


def _step(model, x, offload):
    model.zero_grad(set_to_none=True)
    context = offload if offload is not None else torch.enable_grad()
    with context:
        hidden = torch.relu(model[0](x))
        loss = model[1](hidden * hidden).square().mean()
    loss.backward()
    grads = [p.grad.clone() for p in model.parameters()]
    if offload is not None:
        offload.reset()
    return loss.detach(), grads


@cuda
def test_offload_is_exact_and_reuses_buffers():
    device = torch.device("cuda")
    torch.manual_seed(0)
    model = torch.nn.Sequential(
        torch.nn.Linear(256, 512), torch.nn.Linear(512, 8)
    ).to(device)
    x = torch.randn(4096, 256, device=device)
    plain_loss, plain_grads = _step(model, x, None)
    offload = OffloadActivations(min_bytes=1 << 16)
    for _ in range(3):  # buffers from the first step are reused
        loss, grads = _step(model, x, offload)
        assert torch.equal(loss, plain_loss)
        for a, b in zip(grads, plain_grads, strict=True):
            assert torch.equal(a, b)
    pinned = offload.pinned_bytes
    _step(model, x, offload)
    assert offload.pinned_bytes == pinned > 0


@cuda
@pytest.mark.skipif(shutil.which("g++") is None, reason="needs g++")
def test_managed_memory_allocator():
    # The allocator must be installed before CUDA memory is used, so the
    # check runs in a fresh interpreter.
    script = textwrap.dedent(
        """
        import torch
        from topobench.distributed import managed
        managed.enable()
        a = torch.randn(1000, 1000, device="cuda")
        b = (a @ a.t()).sum()
        reference = (a.cpu().double() @ a.cpu().double().t()).sum()
        assert abs(b.item() - reference.item()) / abs(reference.item()) < 1e-4
        assert managed.peak_bytes() >= 4_000_000
        del a
        c = torch.empty(1000, 1000, device="cuda")  # reuses the freed block
        assert managed.reserved_bytes() < 3 * 4_000_000 + (8 << 20)
        print("ok")
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": os.getcwd()},
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().endswith("ok")


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("p", [0.0, 0.3])
def test_relu_dropout_matches_the_modules(device, p):
    """Same output (same random mask) and gradient, keeping only the output."""
    dropout = torch.nn.Dropout(p).train()
    x = torch.randn(300, 16, device=device, dtype=torch.float64)
    upstream = torch.randn(300, 16, device=device, dtype=torch.float64)
    results = []
    for fused in (False, True):
        torch.manual_seed(0)
        leaf = x.clone().requires_grad_()
        out = (
            relu_dropout(leaf, dropout)
            if fused
            else dropout(torch.nn.functional.relu(leaf))
        )
        out.backward(upstream)
        results.append((out.detach(), leaf.grad))
    assert torch.equal(results[0][0], results[1][0])
    assert torch.equal(results[0][1], results[1][1])
    with torch.no_grad():
        assert torch.equal(
            relu_dropout(x, dropout.eval()), torch.nn.functional.relu(x)
        )


def test_linear_of_concat_matches_linear():
    torch.manual_seed(0)
    linear = torch.nn.Linear(10, 4).double()
    parts = [torch.randn(50, 6).double(), torch.randn(50, 4).double()]
    leaves = [part.clone().requires_grad_() for part in parts]
    expected = linear(torch.cat(leaves, dim=1))
    expected.sum().backward()
    grads = [leaf.grad for leaf in leaves] + [linear.weight.grad.clone()]
    linear.zero_grad()
    leaves = [part.clone().requires_grad_() for part in parts]
    out = linear_of_concat(linear, leaves)
    out.sum().backward()
    torch.testing.assert_close(out, expected, rtol=0, atol=1e-12)
    for got, want in zip(
        [leaf.grad for leaf in leaves] + [linear.weight.grad],
        grads,
        strict=True,
    ):
        torch.testing.assert_close(got, want, rtol=0, atol=1e-12)
