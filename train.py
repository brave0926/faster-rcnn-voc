"""Train Faster R-CNN on VOC 2007 trainval and evaluate on VOC 2007 test.

Epochs are counted from 0, in the output and in log.csv. With the defaults,
epochs 0..8 use the full learning rate and epochs 9..11 use 0.1 x of it.

  python train.py --anchors default
  python train.py --anchors square
  python train.py --epochs 1 --train-limit 64 --test-limit 64 --out runs_quick
"""

import argparse
import csv
import json
import math
import os
import random
import time

import numpy as np
import torch
import torchvision
from torch.utils.data import DataLoader, Subset

from data import collate_fn, get_loaders
from model import ANCHOR_OPTIONS, build_model, count_parameters
from voc_eval import evaluate

LOSS_NAMES = ("loss_classifier", "loss_box_reg", "loss_objectness", "loss_rpn_box_reg")
LOG_COLUMNS = ("epoch", "lr", "loss", *LOSS_NAMES, "map", "map_area", "time_s")
WARMUP_FACTOR = 0.001
MAX_GRAD_NORM = 10.0


def parse_args():
    p = argparse.ArgumentParser(description="Train Faster R-CNN on Pascal VOC 2007")
    p.add_argument("--anchors", choices=ANCHOR_OPTIONS, default="default")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--warmup-iters", type=int, default=500)
    p.add_argument("--lr-step", type=int, default=9, help="epoch (from 0) where lr drops x0.1")
    p.add_argument("--eval-every", type=int, default=2, help="evaluate every N epochs")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", default="runs")
    p.add_argument("--train-limit", type=int, default=0, help="first N train images (0 = all)")
    p.add_argument("--test-limit", type=int, default=0, help="first N test images (0 = all)")
    args = p.parse_args()
    if args.epochs < 1 or args.eval_every < 1:
        p.error("--epochs and --eval-every must be at least 1")
    return args


def limit_loader(loader, n, shuffle):
    """Return a loader over the first n images only (n = 0: unchanged)."""
    if n <= 0:
        return loader
    subset = Subset(loader.dataset, range(min(n, len(loader.dataset))))
    return DataLoader(
        subset, batch_size=loader.batch_size, shuffle=shuffle,
        num_workers=loader.num_workers, collate_fn=collate_fn, pin_memory=True,
        persistent_workers=loader.persistent_workers,
    )


def learning_rate(args, epoch, iteration):
    """Learning rate for a global iteration (both counters start at 0)."""
    # Step schedule: x0.1 from epoch lr_step on.
    lr = args.lr * (0.1 if epoch >= args.lr_step else 1.0)
    # Linear warmup from 0.001 * lr to lr over the first iterations.
    if iteration < args.warmup_iters:
        alpha = iteration / args.warmup_iters
        lr *= WARMUP_FACTOR + (1.0 - WARMUP_FACTOR) * alpha
    return lr


def train_one_epoch(model, loader, optimizer, device, args, epoch):
    """Train for one epoch; return (average losses, last learning rate)."""
    model.train()
    sums = dict.fromkeys(("loss", *LOSS_NAMES), 0.0)

    for i, (images, targets) in enumerate(loader):
        # Set the learning rate for this iteration.
        lr = learning_rate(args, epoch, epoch * len(loader) + i)
        for group in optimizer.param_groups:
            group["lr"] = lr

        # The model only needs the boxes and labels of the targets.
        images = [img.to(device, non_blocking=True) for img in images]
        targets = [
            {k: t[k].to(device, non_blocking=True) for k in ("boxes", "labels")}
            for t in targets
        ]

        # Forward pass in bfloat16 (which needs no gradient scaler).
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            loss_dict = model(images, targets)
            loss = sum(loss_dict.values())

        # Fetch all losses in one GPU -> CPU transfer; stop if training diverged.
        values = torch.stack([loss, *(loss_dict[k] for k in LOSS_NAMES)]).detach().tolist()
        if not math.isfinite(values[0]):
            raise RuntimeError(f"loss is {values[0]} at epoch {epoch}, iter {i}: {loss_dict}")

        # Backward pass, gradient clipping, update.
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], MAX_GRAD_NORM
        )
        optimizer.step()

        # Running sums for the epoch averages, and a progress line.
        for name, value in zip(sums, values):
            sums[name] += value
        if i % 100 == 0 or i == len(loader) - 1:
            print(f"epoch {epoch:2d}  iter {i:4d}/{len(loader)}  "
                  f"loss {values[0]:.4f}  lr {lr:.6f}", flush=True)

    return {name: total / len(loader) for name, total in sums.items()}, lr


def save_json(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def main():
    args = parse_args()
    start = time.time()

    # Seeds and device.
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)  # also seeds CUDA
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Data (training: with flip, without difficult objects) and model.
    train_loader, test_loader = get_loaders(args.batch_size, args.workers)
    train_loader = limit_loader(train_loader, args.train_limit, shuffle=True)
    test_loader = limit_loader(test_loader, args.test_limit, shuffle=False)
    model = build_model(args.anchors).to(device)
    optimizer = torch.optim.SGD(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay,
    )

    # Output folder and config.json.
    out_dir = os.path.join(args.out, args.anchors)
    os.makedirs(out_dir, exist_ok=True)
    total, trainable = count_parameters(model)
    gpu = torch.cuda.get_device_name(device) if device.type == "cuda" else None
    save_json(os.path.join(out_dir, "config.json"), {
        **vars(args),
        "num_parameters": total,
        "num_trainable_parameters": trainable,
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "gpu": gpu,
    })
    print(f"anchors={args.anchors}  device={gpu or device}  "
          f"train images={len(train_loader.dataset)}  test images={len(test_loader.dataset)}",
          flush=True)

    # Start a new log.csv (a previous run in the same folder is overwritten).
    log_path = os.path.join(out_dir, "log.csv")
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(LOG_COLUMNS)

    for epoch in range(args.epochs):
        # Train.
        epoch_start = time.time()
        losses, lr = train_one_epoch(model, train_loader, optimizer, device, args, epoch)
        train_time = time.time() - epoch_start
        print(f"epoch {epoch:2d}  done in {train_time:.0f} s  " +
              "  ".join(f"{k} {v:.4f}" for k, v in losses.items()), flush=True)

        # Save the final weights before the evaluation, so that a problem
        # there cannot lose the training.
        last = epoch == args.epochs - 1
        if last:
            torch.save(model.state_dict(), os.path.join(out_dir, "model.pt"))

        # Evaluate every eval_every epochs and always after the last one.
        result = None
        if last or (epoch + 1) % args.eval_every == 0:
            eval_start = time.time()
            result = evaluate(model, test_loader, device)
            print(f"epoch {epoch:2d}  mAP {result['mAP']:.4f}  "
                  f"mAP_area {result['mAP_area']:.4f}  "
                  f"eval time {time.time() - eval_start:.0f} s", flush=True)

        # One log row per epoch, written immediately. time_s is training only.
        row = {
            "epoch": epoch, "lr": f"{lr:.6g}",
            **{k: f"{v:.5f}" for k, v in losses.items()},
            "map": f"{result['mAP']:.5f}" if result else "",
            "map_area": f"{result['mAP_area']:.5f}" if result else "",
            "time_s": f"{train_time:.1f}",
        }
        with open(log_path, "a", newline="") as f:
            csv.DictWriter(f, LOG_COLUMNS).writerow(row)

    # Per-class AP of the final evaluation (the last epoch always has one).
    save_json(os.path.join(out_dir, "ap.json"), result["ap"])

    minutes = (time.time() - start) / 60
    print(f"Done in {minutes:.1f} min. Final mAP: {100 * result['mAP']:.2f}% -> {out_dir}/")


if __name__ == "__main__":
    main()
