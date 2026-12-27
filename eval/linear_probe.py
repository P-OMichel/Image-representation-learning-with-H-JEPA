import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


def train_linear_probe(
    train_feats: torch.Tensor,
    train_labels: torch.Tensor,
    val_feats: torch.Tensor,
    val_labels: torch.Tensor,
    epochs: int = 50,
    lr: float = 1e-2,
    batch_size: int = 256,
    device: str = "cuda",
) -> float:
    """Fits a frozen linear classifier on extracted embeddings and returns Top-1 accuracy."""
    num_classes = int(train_labels.max().item()) + 1
    clf = nn.Linear(train_feats.size(1), num_classes).to(device)
    opt = torch.optim.AdamW(clf.parameters(), lr=lr, weight_decay=1e-4)

    loader = DataLoader(TensorDataset(train_feats, train_labels), batch_size=batch_size, shuffle=True)
    for _ in range(epochs):
        clf.train()
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(clf(x), y)
            loss.backward()
            opt.step()

    clf.eval()
    with torch.no_grad():
        preds = clf(val_feats.to(device)).argmax(dim=1)
        acc = (preds == val_labels.to(device)).float().mean().item()
    return float(acc)