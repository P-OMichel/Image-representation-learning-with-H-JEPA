import torch
import torch.nn.functional as F


@torch.no_grad()
def knn_evaluate(
    train_feats: torch.Tensor,
    train_labels: torch.Tensor,
    val_feats: torch.Tensor,
    val_labels: torch.Tensor,
    k: int = 20,
    temperature: float = 0.07,
) -> float:
    """Weighted cosine k-NN Top-1 accuracy."""
    train_feats = F.normalize(train_feats.float(), dim=1)
    val_feats = F.normalize(val_feats.float(), dim=1)
    num_classes = int(train_labels.max().item()) + 1

    sim = val_feats @ train_feats.T
    topk_sim, topk_idx = sim.topk(k=k, dim=1)
    topk_labels = train_labels[topk_idx]
    weights = torch.exp(topk_sim / temperature)

    scores = torch.zeros(val_feats.size(0), num_classes, device=val_feats.device)
    scores.scatter_add_(1, topk_labels, weights)
    preds = scores.argmax(dim=1)
    return float((preds == val_labels).float().mean().item())