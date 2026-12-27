import argparse
import json
import os
import subprocess
from dataclasses import asdict

import torch
import yaml
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms

from eval.rankme import compute_rankme
from models import IJEPA, IJEPAConfig, SpatialHJEPA, SpatialHJEPAConfig


def get_git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def build_dataloader(data_dir: str | None, img_size: int, batch_size: int) -> DataLoader:
    if data_dir and os.path.isdir(data_dir):
        tfm = transforms.Compose([
            transforms.RandomResizedCrop(img_size),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ])
        ds = datasets.ImageFolder(data_dir, transform=tfm)
        return DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)

    dummy = torch.randn(256, 3, img_size, img_size)
    return DataLoader(TensorDataset(dummy), batch_size=batch_size, shuffle=True)


def save_checkpoint(model, optimizer, model_type: str, epoch: int, git_sha: str, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        {
            "model_type": model_type,
            "epoch": epoch,
            "git_commit": git_sha,
            "config": asdict(model.cfg),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
        },
        path,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, choices=["hjepa", "ijepa"], default="hjepa")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--data_dir", type=str, default=None)
    parser.add_argument("--save_dir", type=str, default="./runs")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        raw_cfg = yaml.safe_load(f)

    run_name = raw_cfg.pop("run_name")
    epochs = raw_cfg.pop("epochs")
    batch_size = raw_cfg.pop("batch_size")
    lr = raw_cfg.pop("lr")
    weight_decay = raw_cfg.pop("weight_decay")

    if args.model == "ijepa":
        cfg = IJEPAConfig(**raw_cfg)
        model = IJEPA(cfg)
    else:
        cfg = SpatialHJEPAConfig(**raw_cfg)
        model = SpatialHJEPA(cfg)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    git_sha = get_git_commit()
    loader = build_dataloader(args.data_dir, cfg.img_size, batch_size)
    model = model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda"))

    out_dir = os.path.join(args.save_dir, run_name)
    os.makedirs(out_dir, exist_ok=True)
    metrics_path = os.path.join(out_dir, "metrics.jsonl")

    for epoch in range(1, epochs + 1):
        model.train()
        running = {}
        for batch in loader:
            images = batch[0] if isinstance(batch, (list, tuple)) else batch
            images = images.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                loss, logs = model(images)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            model.update_ema()

            for k, v in logs.items():
                running[k] = running.get(k, 0.0) + v

        summary = {k: round(v / len(loader), 4) for k, v in running.items()}
        summary["epoch"] = epoch
        summary["git_commit"] = git_sha

        model.eval()
        with torch.no_grad():
            sample = next(iter(loader))
            sample_x = (sample[0] if isinstance(sample, (list, tuple)) else sample).to(device)
            summary["rankme_l1"] = round(compute_rankme(model.extract_features(sample_x, "l1")), 2)
            if args.model == "hjepa":
                summary["rankme_l2"] = round(compute_rankme(model.extract_features(sample_x, "l2")), 2)

        print(f"[{run_name}] {summary}")
        with open(metrics_path, "a") as f:
            f.write(json.dumps(summary) + "\n")

        save_checkpoint(model, optimizer, args.model, epoch, git_sha, os.path.join(out_dir, f"ckpt_epoch_{epoch}.pt"))

    save_checkpoint(model, optimizer, args.model, epochs, git_sha, os.path.join(out_dir, "final.pt"))
    print(f"Finished. Saved final checkpoint to {os.path.join(out_dir, 'final.pt')}")


if __name__ == "__main__":
    main()