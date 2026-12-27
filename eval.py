import argparse
import json
import os
from typing import Dict, List

import torch
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms

from eval.knn import knn_evaluate
from eval.linear_probe import train_linear_probe
from eval.rankme import compute_rankme
from models import IJEPA, IJEPAConfig, SpatialHJEPA, SpatialHJEPAConfig


def build_probe_loaders(
    data_dir: str | None,
    img_size: int,
    batch_size: int,
) -> tuple[DataLoader, DataLoader]:
    """Builds train/val loaders for linear probe & k-NN; falls back to dummy data."""
    if data_dir and os.path.isdir(data_dir):
        tfm = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ])
        train_dir = os.path.join(data_dir, "train")
        val_dir = os.path.join(data_dir, "val")
        if os.path.isdir(train_dir) and os.path.isdir(val_dir):
            train_ds = datasets.ImageFolder(train_dir, transform=tfm)
            val_ds = datasets.ImageFolder(val_dir, transform=tfm)
            return (
                DataLoader(train_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True),
                DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True),
            )

    # Smoke-test fallback with 5 synthetic classes
    train_x = torch.randn(100, 3, img_size, img_size)
    train_y = torch.randint(0, 5, (100,))
    val_x = torch.randn(40, 3, img_size, img_size)
    val_y = torch.randint(0, 5, (40,))
    return (
        DataLoader(TensorDataset(train_x, train_y), batch_size=batch_size, shuffle=False),
        DataLoader(TensorDataset(val_x, val_y), batch_size=batch_size, shuffle=False),
    )


@torch.no_grad()
def extract_split(model, loader: DataLoader, device: str, level: str = "l1") -> tuple[torch.Tensor, torch.Tensor]:
    feats, labels = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        z = model.extract_features(x, level=level)
        feats.append(z.cpu())
        labels.append(y)
    return torch.cat(feats, dim=0), torch.cat(labels, dim=0)


def load_scratch_checkpoint(ckpt_path: str, device: str):
    ckpt = torch.load(ckpt_path, map_location=device)
    model_type = ckpt.get("model_type", "hjepa")
    cfg_dict = ckpt["config"]

    if model_type == "ijepa":
        model = IJEPA(IJEPAConfig(**cfg_dict)).to(device)
    else:
        model = SpatialHJEPA(SpatialHJEPAConfig(**cfg_dict)).to(device)

    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, model_type, ckpt.get("git_commit", "unknown")


@torch.no_grad()
def eval_hf_ijepa(model_id: str, train_loader: DataLoader, val_loader: DataLoader, device: str) -> Dict:
    from transformers import IJepaModel

    hf_model = IJepaModel.from_pretrained(model_id).to(device).eval()

    def collect(loader):
        feats, labels = [], []
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            out = hf_model(pixel_values=x).last_hidden_state.mean(dim=1)
            feats.append(out.cpu())
            labels.append(y)
        return torch.cat(feats, dim=0), torch.cat(labels, dim=0)

    tr_f, tr_y = collect(train_loader)
    va_f, va_y = collect(val_loader)
    return {
        "name": f"hf:{model_id}",
        "type": "pretrained_ref",
        "git_commit": "n/a",
        "rankme": round(compute_rankme(va_f), 2),
        "knn_20": round(knn_evaluate(tr_f, tr_y, va_f, va_y, k=20) * 100, 2),
        "linear_probe": round(train_linear_probe(tr_f, tr_y, va_f, va_y, device=device) * 100, 2),
    }


def print_markdown_table(rows: List[Dict]):
    headers = ["Model", "Type", "Commit", "RankMe", "k-NN@20 (%)", "Linear Probe (%)"]
    print("| " + " | ".join(headers) + " |")
    print("| " + " | ".join(["---"] * len(headers)) + " |")
    for r in rows:
        print(
            f"| {r['name']} | {r['type']} | {r['git_commit']} | "
            f"{r['rankme']} | {r['knn_20']} | {r['linear_probe']} |"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints", nargs="*", default=[], help="Paths to .pt checkpoints.")
    parser.add_argument("--hf_ijepa", type=str, default=None, help="Optional HF pretrained I-JEPA ID.")
    parser.add_argument("--data_dir", type=str, default=None, help="Dir containing train/ and val/ folders.")
    parser.add_argument("--img_size", type=int, default=224)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--level", type=str, choices=["l1", "l2"], default="l1")
    parser.add_argument("--out_json", type=str, default=None)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_loader, val_loader = build_probe_loaders(args.data_dir, args.img_size, args.batch_size)

    results: List[Dict] = []
    for ckpt_path in args.checkpoints:
        model, model_type, git_sha = load_scratch_checkpoint(ckpt_path, device)
        tr_f, tr_y = extract_split(model, train_loader, device, level=args.level)
        va_f, va_y = extract_split(model, val_loader, device, level=args.level)
        run_label = os.path.basename(os.path.dirname(ckpt_path)) or os.path.basename(ckpt_path)
        results.append({
            "name": f"{run_label} ({args.level})",
            "type": f"scratch_{model_type}",
            "git_commit": git_sha,
            "rankme": round(compute_rankme(va_f), 2),
            "knn_20": round(knn_evaluate(tr_f, tr_y, va_f, va_y, k=20) * 100, 2),
            "linear_probe": round(train_linear_probe(tr_f, tr_y, va_f, va_y, device=device) * 100, 2),
        })

    if args.hf_ijepa:
        results.append(eval_hf_ijepa(args.hf_ijepa, train_loader, val_loader, device))

    print_markdown_table(results)

    if args.out_json:
        os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
        with open(args.out_json, "w") as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()