from typing import Tuple
import torch
import torch.nn.functional as F


def sample_aligned_masks(
    batch_size: int,
    grid_size: int,
    coarse_grid: int,
    mask_ratio: float,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Samples random patch target indices on the Level-1 grid and projects their exact
    spatial footprint onto the Level-2 coarse grid so Level 2 cannot peek at masked targets.

    Returns:
        ctx_idx: (B, N - num_tgt) visible Level-1 token indices
        tgt_idx: (B, num_tgt) masked Level-1 target indices
        coarse_mask: (B, coarse_grid * coarse_grid) bool mask (True = masked)
    """
    num_tokens = grid_size * grid_size
    num_tgt = max(1, int(mask_ratio * num_tokens))

    rand_perm = torch.argsort(torch.rand(batch_size, num_tokens, device=device), dim=1)
    tgt_idx = rand_perm[:, :num_tgt]
    ctx_idx = rand_perm[:, num_tgt:]

    mask_grid = torch.zeros(batch_size, grid_size, grid_size, device=device, dtype=torch.bool)
    b_idx = torch.arange(batch_size, device=device).unsqueeze(-1)
    mask_grid[b_idx, tgt_idx // grid_size, tgt_idx % grid_size] = True

    coarse_mask = (
        F.adaptive_max_pool2d(mask_grid.float(), (coarse_grid, coarse_grid)) > 0.5
    ).flatten(1)
    return ctx_idx, tgt_idx, coarse_mask