"""
Correctness test for the DISTRIBUTED RB-SigLIP loss gradient.

Verifies that training with the all-gather loss across W ranks produces the same
model-parameter gradient as a single process computing the full global-batch
loss.  This validates the gradient-cancellation argument (all-gather backward
all-reduce-SUM  x  DDP 1/W averaging = exact global-batch gradient).

Run on CPU with gloo:
    torchrun --standalone --nproc_per_node=2 tests/test_distributed_loss.py

Exit code 0 and "[PASS]" on rank 0 means the distributed gradient matches the
reference within tolerance.
"""
import os
import sys

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from loss import RBSigLipLoss  # noqa: E402


class TinyTower(nn.Module):
    """Maps a fixed input vector to an embedding (so we have real parameters)."""
    def __init__(self, d_in=16, d_out=8):
        super().__init__()
        self.img = nn.Linear(d_in, d_out, bias=False)
        self.txt = nn.Linear(d_in, d_out, bias=False)

    def forward(self, xi, xt):
        return self.img(xi), self.txt(xt)


def make_data(global_bs, d_in, seed=0):
    g = torch.Generator().manual_seed(seed)
    xi = torch.randn(global_bs, d_in, generator=g)
    xt = torch.randn(global_bs, d_in, generator=g)
    return xi, xt


def reference_grad(global_bs, d_in, d_out):
    """Single-process full-batch gradient (ground truth)."""
    torch.manual_seed(123)
    model = TinyTower(d_in, d_out)
    crit = RBSigLipLoss(t_init=10.0, b_rel_init=0.1, learn_t=True, learn_b_rel=True,
                        gather_distributed=False)
    xi, xt = make_data(global_bs, d_in)
    img, txt = model(xi, xt)
    img = torch.nn.functional.normalize(img, dim=-1)
    txt = torch.nn.functional.normalize(txt, dim=-1)
    loss, _ = crit(img, txt)
    loss.backward()
    grads = {n: p.grad.clone() for n, p in model.named_parameters()}
    grads["t_logit"] = crit.t_logit.grad.clone()
    grads["b_rel"] = crit.b_rel.grad.clone()
    return loss.item(), grads


def main():
    dist.init_process_group(backend="gloo")
    rank = dist.get_rank()
    world = dist.get_world_size()

    d_in, d_out = 16, 8
    local_bs = 6
    global_bs = local_bs * world

    # Reference (every rank computes it identically; cheap).
    ref_loss, ref_grads = reference_grad(global_bs, d_in, d_out)

    # Distributed run: same init, same data, sharded across ranks.
    torch.manual_seed(123)              # identical model init on all ranks
    model = TinyTower(d_in, d_out)
    model = DDP(model)
    crit = RBSigLipLoss(t_init=10.0, b_rel_init=0.1, learn_t=True, learn_b_rel=True,
                        gather_distributed=True)

    xi, xt = make_data(global_bs, d_in)         # identical full data on all ranks
    sl = slice(rank * local_bs, (rank + 1) * local_bs)
    xi_local, xt_local = xi[sl], xt[sl]

    img, txt = model(xi_local, xt_local)
    img = torch.nn.functional.normalize(img, dim=-1)
    txt = torch.nn.functional.normalize(txt, dim=-1)
    loss, _ = crit(img, txt)
    loss.backward()

    # Compare gradients.
    ok = True
    msgs = []
    for n, p in model.module.named_parameters():
        diff = (p.grad - ref_grads[n]).abs().max().item()
        if diff > 1e-4:
            ok = False
        msgs.append(f"{n}: max|Δgrad|={diff:.2e}")
    # criterion scalars (not DDP-wrapped; identical full loss -> identical grad)
    for n, g in [("t_logit", crit.t_logit.grad), ("b_rel", crit.b_rel.grad)]:
        diff = (g - ref_grads[n]).abs().max().item()
        if diff > 1e-4:
            ok = False
        msgs.append(f"{n}: max|Δgrad|={diff:.2e}")

    loss_diff = abs(loss.item() - ref_loss)
    if rank == 0:
        print(f"world={world} local_bs={local_bs} global_bs={global_bs}")
        print(f"loss (dist)={loss.item():.6f}  loss (ref)={ref_loss:.6f}  Δ={loss_diff:.2e}")
        for m in msgs:
            print("  ", m)
        print("[PASS]" if (ok and loss_diff < 1e-4) else "[FAIL]")
    dist.barrier()
    dist.destroy_process_group()
    if rank == 0 and not (ok and loss_diff < 1e-4):
        sys.exit(1)


if __name__ == "__main__":
    main()
