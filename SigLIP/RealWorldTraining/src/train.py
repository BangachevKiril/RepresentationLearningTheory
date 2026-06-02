"""
SigLIP training with controllable relative bias (RB-SigLIP), for the modality-gap
experiment.  Multi-GPU via torchrun + DDP.  bf16 autocast.

The experiment knob is `--b-rel` together with `--freeze-b-rel`:
  * Baseline (natural SigLIP):   --learn-b-rel             (b_rel learnable)
  * Sweep point:                 --b-rel 0.3 --freeze-b-rel (b_rel fixed at 0.3)

Theory (arXiv:2509.18552, Thm 3.6): a modality gap (linear separability of the
two modalities) exists iff the achievable margin m > |b_rel|.  By freezing b_rel
at increasing magnitudes we push past the achievable margin and expect the gap
to close.

Launch (4x H200):
  torchrun --standalone --nproc_per_node=4 src/train.py \
      --data "/data/cc12m/{00000..01242}.tar" --dataset-size 10000000 \
      --config S16 --global-batch 8192 --epochs 5 \
      --b-rel 0.0 --learn-b-rel --out runs/baseline

Smoke test (CPU/1 GPU, no data):
  python3 src/train.py --synthetic --config S16 --global-batch 64 \
      --steps 20 --out runs/smoke
"""

import argparse
import json
import math
import os
import sys
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import build_model                      # noqa: E402
from loss import RBSigLipLoss                       # noqa: E402
import data as datamod                              # noqa: E402


# --------------------------------------------------------------------------- #
# Distributed helpers
# --------------------------------------------------------------------------- #
def setup_dist():
    if "RANK" in os.environ and int(os.environ.get("WORLD_SIZE", "1")) > 1:
        dist.init_process_group(backend="nccl")
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        return True, dist.get_rank(), dist.get_world_size(), local_rank
    return False, 0, 1, 0


def is_main(rank):
    return rank == 0


# --------------------------------------------------------------------------- #
# LR schedule: linear warmup -> cosine decay to 0.
# --------------------------------------------------------------------------- #
def lr_at(step, warmup, total, peak_lr):
    if step < warmup:
        return peak_lr * (step + 1) / max(1, warmup)
    if step >= total:
        return 0.0
    prog = (step - warmup) / max(1, total - warmup)
    return 0.5 * peak_lr * (1 + math.cos(math.pi * prog))


# --------------------------------------------------------------------------- #
def main():
    p = argparse.ArgumentParser()
    # data
    p.add_argument("--data", type=str, default=None, help="webdataset shards path/brace")
    p.add_argument("--dataset-size", type=int, default=None,
                   help="approx number of training pairs (for steps/epoch)")
    p.add_argument("--synthetic", action="store_true", help="use synthetic data (smoke test)")
    p.add_argument("--tokenizer", type=str, default="google/siglip-base-patch16-224")
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--workers", type=int, default=8)
    # model
    p.add_argument("--config", type=str, default="S16", choices=["S16", "B16"])
    p.add_argument("--max-len", type=int, default=64)
    p.add_argument("--pretrained-image", action="store_true")
    # loss / experiment knob
    p.add_argument("--t-init", type=float, default=10.0)
    p.add_argument("--b-rel", type=float, default=1.0,
                   help="initial (or frozen) relative bias; init 1.0 == standard b=-10 at t=10")
    p.add_argument("--learn-b-rel", action="store_true", help="make b_rel learnable (baseline)")
    p.add_argument("--freeze-b-rel", action="store_true", help="freeze b_rel at --b-rel (sweep)")
    p.add_argument("--freeze-t", action="store_true", help="freeze temperature t")
    # optim
    p.add_argument("--global-batch", type=int, default=8192)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--beta2", type=float, default=0.95)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--epochs", type=float, default=5.0)
    p.add_argument("--steps", type=int, default=None, help="override total steps (else from epochs)")
    p.add_argument("--warmup", type=int, default=None, help="warmup steps (default 3%)")
    p.add_argument("--precision", type=str, default="bf16", choices=["bf16", "fp32"])
    # io
    p.add_argument("--out", type=str, required=True)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--save-every", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    distributed, rank, world, local_rank = setup_dist()
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed + rank)

    if args.learn_b_rel and args.freeze_b_rel:
        raise SystemExit("Choose either --learn-b-rel or --freeze-b-rel, not both.")
    learn_b_rel = args.learn_b_rel or not args.freeze_b_rel

    if is_main(rank):
        os.makedirs(args.out, exist_ok=True)
        with open(os.path.join(args.out, "config.json"), "w") as f:
            json.dump(vars(args), f, indent=2)
        print(f"[init] world={world} device={device} config={args.config} "
              f"global_batch={args.global_batch} b_rel={args.b_rel} "
              f"{'(learnable)' if learn_b_rel else '(FROZEN)'}", flush=True)

    local_batch = args.global_batch // world
    if local_batch * world != args.global_batch and is_main(rank):
        print(f"[warn] global_batch not divisible by world; using local_batch={local_batch}", flush=True)

    # ---- tokenizer + data ----
    if args.synthetic:
        pad_id = 1
        vocab_size = 32000
        ds = datamod.SyntheticPairs(n=max(4096, local_batch * 50), image_size=args.image_size,
                                    vocab_size=vocab_size, max_len=args.max_len, pad_id=pad_id)
        loader = DataLoader(ds, batch_size=local_batch, shuffle=True,
                            num_workers=args.workers, drop_last=True,
                            collate_fn=datamod.synthetic_collate)
        steps_per_epoch = len(ds) // local_batch
    else:
        tokenizer = datamod.SiglipTextTokenizer(args.tokenizer, args.max_len)
        pad_id = tokenizer.pad_id
        vocab_size = tokenizer.vocab_size
        if args.data is None:
            raise SystemExit("Provide --data shards or use --synthetic.")
        wds_ds = datamod.build_webdataset(args.data, args.image_size, tokenizer, train=True)
        loader = DataLoader(wds_ds, batch_size=local_batch, num_workers=args.workers,
                            collate_fn=datamod.make_collate(tokenizer),
                            drop_last=True, pin_memory=True)
        if args.dataset_size is None:
            raise SystemExit("Provide --dataset-size (approx pairs) when using webdataset.")
        steps_per_epoch = args.dataset_size // args.global_batch

    total_steps = args.steps or int(steps_per_epoch * args.epochs)
    warmup = args.warmup if args.warmup is not None else max(1, int(0.03 * total_steps))
    if is_main(rank):
        print(f"[init] steps_per_epoch~{steps_per_epoch} total_steps={total_steps} "
              f"warmup={warmup}", flush=True)

    # ---- model + loss ----
    model = build_model(args.config, args.image_size, vocab_size, args.max_len,
                        pad_id, args.pretrained_image).to(device)
    if is_main(rank) and getattr(model.image, "used_fallback", False):
        print(f"[info] no named timm SigLIP tower for this size; using "
              f"{model.image._fallback_name} (SigLIP-style attention pooling). "
              f"This is the intended path for the S16 config.", flush=True)

    criterion = RBSigLipLoss(
        t_init=args.t_init, b_rel_init=args.b_rel,
        learn_t=not args.freeze_t, learn_b_rel=learn_b_rel,
        gather_distributed=True,
    ).to(device)

    if distributed:
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=False)
        # The criterion's t_logit / b_rel are constructed from the same scalar
        # inits on every rank, so they start identical and receive identical
        # gradients (the full loss L is the same on each rank) -> they stay in
        # sync without DDP-wrapping or an explicit broadcast.

    params = list(model.parameters()) + [p for p in criterion.parameters()]
    optim = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, args.beta2),
                              weight_decay=args.wd)

    amp_dtype = torch.bfloat16 if args.precision == "bf16" and torch.cuda.is_available() else torch.float32
    use_amp = amp_dtype == torch.bfloat16

    # ---- train loop ----
    model.train()
    step = 0
    t_start = time.time()
    data_iter = iter(loader)
    while step < total_steps:
        try:
            images, input_ids, attn = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            images, input_ids, attn = next(data_iter)

        images = images.to(device, non_blocking=True)
        input_ids = input_ids.to(device, non_blocking=True)
        attn = attn.to(device, non_blocking=True)

        lr = lr_at(step, warmup, total_steps, args.lr)
        for g in optim.param_groups:
            g["lr"] = lr

        optim.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda" if torch.cuda.is_available() else "cpu",
                            dtype=amp_dtype, enabled=use_amp):
            img_emb, txt_emb = model(images, input_ids, attn)
            loss, stats = criterion(img_emb.float(), txt_emb.float())

        loss.backward()
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
        optim.step()

        if is_main(rank) and (step % args.log_every == 0 or step == total_steps - 1):
            dt = time.time() - t_start
            ips = (step + 1) * args.global_batch / dt
            print(f"[step {step:>6}/{total_steps}] loss={stats['loss'].item():.4f} "
                  f"t={stats['t'].item():.2f} b_rel={stats['b_rel'].item():.4f} "
                  f"b={stats['b_dm'].item():.2f} pos={stats['pos_sim_mean'].item():.3f} "
                  f"neg={stats['neg_sim_mean'].item():.3f} lr={lr:.2e} "
                  f"gbs={int(stats['global_batch'].item())} {ips:.0f}img/s", flush=True)

        if is_main(rank) and step > 0 and step % args.save_every == 0:
            save_ckpt(args.out, model, criterion, optim, step, distributed)

        step += 1

    if is_main(rank):
        save_ckpt(args.out, model, criterion, optim, step, distributed, final=True)
        print(f"[done] trained {total_steps} steps in {time.time()-t_start:.0f}s", flush=True)

    if distributed:
        dist.barrier()
        dist.destroy_process_group()


def save_ckpt(out, model, criterion, optim, step, distributed, final=False):
    raw = model.module if distributed else model
    name = "final.pt" if final else f"step{step}.pt"
    torch.save({
        "step": step,
        "model": raw.state_dict(),
        "criterion": criterion.state_dict(),
        "t": criterion.t.item(),
        "b_rel": criterion.b_rel.item(),
    }, os.path.join(out, name))
    print(f"[ckpt] saved {name}", flush=True)


if __name__ == "__main__":
    main()
