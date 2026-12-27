import torch


@torch.no_grad()
def compute_rankme(embeddings: torch.Tensor, eps: float = 1e-7) -> float:
    """
    Effective rank (RankMe) metric to detect dimensional collapse.
    embeddings: (N, D) tensor on CPU or GPU.
    """
    z = embeddings.float()
    z = z - z.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(z)
    p = s / (s.sum() + eps)
    entropy = -(p * torch.log(p + eps)).sum()
    return float(torch.exp(entropy).item())