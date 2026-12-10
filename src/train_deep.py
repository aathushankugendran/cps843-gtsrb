"""Track B training loop: compact CNN from scratch, or ResNet-18 fine-tuning.

AdamW + cosine schedule + label smoothing + optional class-weighted loss.
Model selection is on validation macro-F1 rather than accuracy, because with a
10:1 class imbalance accuracy is dominated by the frequent classes.
"""
from __future__ import annotations

import argparse
import copy
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from .classes import NUM_CLASSES
from .common import CKPT, LOG, RESULTS, Config, environment_stamp, get_device, save_json, set_seed
from .data.datasets import GTSRBTensorDataset, build_augmentation, channel_stats, seed_worker
from .data.preprocess import load_cache
from .data.splits import load_split
from .models.cnn import CompactCNN
from .models.resnet import IMAGENET_MEAN, IMAGENET_STD, build_resnet18
from .predictions import save_predictions


def _final_map(size: int) -> int:
    """Side of ResNet-18's last feature map: five stride-2 stages, each ceil(m/2)."""
    for _ in range(5):
        size = (size + 1) // 2
    return size


def build_model(cfg: Config) -> nn.Module:
    if cfg.arch == "compact_cnn":
        return CompactCNN(num_classes=NUM_CLASSES)
    if cfg.arch == "resnet18":
        adapt = bool(cfg.extra.get("adapt_stem", False))
        if cfg.image_size < 64 and not adapt:
            LOG.warning(
                "resnet18 at %dpx with the stock stem gives a %dx%d final feature map; "
                "use image_size>=64 or extra.adapt_stem=true",
                cfg.image_size, _final_map(cfg.image_size), _final_map(cfg.image_size),
            )
        return build_resnet18(NUM_CLASSES, pretrained=cfg.pretrained, adapt_stem=adapt)
    raise ValueError(f"unknown arch: {cfg.arch}")


def class_weights(y: np.ndarray) -> torch.Tensor:
    """Inverse-frequency weights normalised to mean 1, so the loss scale (and
    therefore a comparable learning rate) is preserved."""
    counts = np.bincount(y, minlength=NUM_CLASSES).astype(np.float64)
    counts[counts == 0] = 1.0
    w = counts.sum() / (NUM_CLASSES * counts)
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32)


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    probs, trues = [], []
    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True)
        logits = model(xb)
        probs.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
        trues.append(yb.numpy())
    P = np.concatenate(probs)
    y = np.concatenate(trues)
    return y, P.argmax(1), P


def run(cfg: Config, final: bool = False) -> dict:
    set_seed(cfg.seed)
    device = get_device()
    LOG.info("device: %s | arch: %s | %dpx", device, cfg.arch, cfg.image_size)

    cache = load_cache(cfg.image_size, cfg.clahe, cfg.clahe_clip, cfg.clahe_grid)
    train_idx, val_idx = load_split(cfg.split_mode, cfg.val_fraction, cfg.seed)

    if cfg.arch == "resnet18" and (cfg.pretrained or cfg.extra.get("imagenet_norm", False)):
        mean, std = IMAGENET_MEAN, IMAGENET_STD   # must match the pretrained weights
        LOG.info("using ImageNet normalisation for the pretrained backbone")
    else:
        mean, std = channel_stats(cache.X, train_idx)

    aug = build_augmentation(cfg.aug_degrees, cfg.aug_translate, cfg.aug_scale,
                             cfg.aug_brightness, cfg.aug_contrast) if cfg.augment else None

    ds_tr = GTSRBTensorDataset(cache.X, cache.y, train_idx, mean, std, augment=aug)
    ds_va = GTSRBTensorDataset(cache.X, cache.y, val_idx, mean, std, augment=None)

    g = torch.Generator().manual_seed(cfg.seed)
    common = dict(num_workers=cfg.num_workers, pin_memory=(device == "cuda"),
                  worker_init_fn=seed_worker, persistent_workers=cfg.num_workers > 0)
    dl_tr = DataLoader(ds_tr, batch_size=cfg.batch_size, shuffle=True, drop_last=False,
                       generator=g, **common)
    dl_va = DataLoader(ds_va, batch_size=max(256, cfg.batch_size), shuffle=False, **common)

    model = build_model(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    LOG.info("%s: %.2fM parameters", cfg.arch, n_params / 1e6)

    w = class_weights(cache.y[train_idx]).to(device) if cfg.class_weighted_loss else None
    criterion = nn.CrossEntropyLoss(weight=w, label_smoothing=cfg.label_smoothing)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(cfg.epochs, 1))
    use_amp = cfg.amp and device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best = {"macro_f1": -1.0, "epoch": -1, "accuracy": 0.0}
    best_state = copy.deepcopy(model.state_dict())
    history: list[dict] = []
    t_start = time.perf_counter()

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running, seen, correct = 0.0, 0, 0
        pbar = tqdm(dl_tr, desc=f"epoch {epoch}/{cfg.epochs}", leave=False)
        for xb, yb in pbar:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model(xb)
                loss = criterion(out, yb)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            running += loss.item() * yb.size(0)
            seen += yb.size(0)
            correct += (out.argmax(1) == yb).sum().item()
            pbar.set_postfix(loss=f"{running/seen:.3f}", acc=f"{correct/seen:.3f}")
        sched.step()

        yv, pv, _ = predict(model, dl_va, device)
        val_acc = float((yv == pv).mean())
        val_f1 = float(f1_score(yv, pv, average="macro", zero_division=0))
        history.append({
            "epoch": epoch, "train_loss": running / max(seen, 1),
            "train_accuracy": correct / max(seen, 1),
            "val_accuracy": val_acc, "val_macro_f1": val_f1,
            "lr": opt.param_groups[0]["lr"],
        })
        LOG.info("epoch %2d/%d  train_loss %.4f  val_acc %.4f  val_macroF1 %.4f",
                 epoch, cfg.epochs, running / max(seen, 1), val_acc, val_f1)

        if val_f1 > best["macro_f1"]:
            best = {"macro_f1": val_f1, "epoch": epoch, "accuracy": val_acc}
            best_state = copy.deepcopy(model.state_dict())

    train_seconds = time.perf_counter() - t_start
    model.load_state_dict(best_state)
    LOG.info("best epoch %d: val_acc %.4f  val_macroF1 %.4f",
             best["epoch"], best["accuracy"], best["macro_f1"])

    yv, pv, probv = predict(model, dl_va, device)
    save_predictions(cfg.name, "val", yv, pv, probv,
                     meta={"track": "deep", "arch": cfg.arch, "best_epoch": best["epoch"]})

    ckpt = CKPT / f"{cfg.name}.pt"
    torch.save({"state_dict": best_state, "config": cfg.to_dict(),
                "mean": mean, "std": std, "best": best}, ckpt)

    result = {
        "run": cfg.name,
        "track": "deep",
        "config": cfg.to_dict(),
        "n_parameters": int(n_params),
        "pretrained_weights_loaded": bool(getattr(model, "pretrained_weights_loaded", False)),
        "train_seconds": round(train_seconds, 1),
        "best_epoch": best["epoch"],
        "val_accuracy": round(best["accuracy"], 6),
        "val_macro_f1": round(best["macro_f1"], 6),
        "history": history,
        "normalisation": {"mean": mean, "std": std},
        "environment": environment_stamp(),
    }

    if final:
        test_idx = cache.test_indices()
        if len(test_idx) == 0:
            LOG.warning("no test split in cache; skipping final evaluation")
        else:
            ds_te = GTSRBTensorDataset(cache.X, cache.y, test_idx, mean, std, augment=None)
            dl_te = DataLoader(ds_te, batch_size=max(256, cfg.batch_size), shuffle=False, **common)
            yt, pt, probt = predict(model, dl_te, device)
            save_predictions(cfg.name, "test", yt, pt, probt,
                             meta={"track": "deep", "arch": cfg.arch})
            result["test_predictions_written"] = True
            LOG.info("%s: test predictions written; score them with src.evaluate (ledgered)", cfg.name)

    save_json(result, RESULTS / f"train_{cfg.name}.json")
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--name", default=None)
    ap.add_argument("--seed", type=int, default=None)
    a = ap.parse_args(argv)

    cfg = Config.load(a.config)
    if a.epochs is not None:
        cfg.epochs = a.epochs
    if a.name:
        cfg.name = a.name
    if a.seed is not None:
        cfg.seed = a.seed
    run(cfg, final=a.final)
    return 0


if __name__ == "__main__":
    sys.exit(main())
