import copy
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .hjepa import PatchEmbed, TransformerBlock
from .masks import sample_aligned_masks


@dataclass
class IJEPAConfig:
    img_size: int = 224
    patch_size: int = 16
    grid_size: int = 14
    embed_dim: int = 384
    depth: int = 6
    predictor_depth: int = 4
    num_heads: int = 6
    mask_ratio: float = 0.25
    ema_momentum: float = 0.996


class IJEPAPredictor(nn.Module):
    def __init__(self, cfg: IJEPAConfig):
        super().__init__()
        num_patches = cfg.grid_size * cfg.grid_size
        self.mask_token = nn.Parameter(torch.zeros(1, 1, cfg.embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, cfg.embed_dim))
        self.blocks = nn.ModuleList(
            [TransformerBlock(cfg.embed_dim, cfg.num_heads) for _ in range(cfg.predictor_depth)]
        )
        self.norm = nn.LayerNorm(cfg.embed_dim)
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(
        self,
        ctx_tokens: torch.Tensor,
        ctx_indices: torch.Tensor,
        target_indices: torch.Tensor,
    ) -> torch.Tensor:
        b, _, d = ctx_tokens.shape
        b_idx = torch.arange(b, device=ctx_tokens.device).unsqueeze(-1)
        num_patches = self.pos_embed.size(1)

        canvas = (self.mask_token.expand(b, num_patches, d) + self.pos_embed).clone()
        canvas[b_idx, ctx_indices] = ctx_tokens + self.pos_embed[0, ctx_indices]

        for blk in self.blocks:
            canvas = blk(canvas)
        canvas = self.norm(canvas)
        return canvas[b_idx, target_indices]


class IJEPA(nn.Module):
    """Single-level from-scratch I-JEPA baseline matching SpatialHJEPA's conventions."""

    def __init__(self, cfg: IJEPAConfig):
        super().__init__()
        self.cfg = cfg
        self.patch_embed = PatchEmbed(cfg.img_size, cfg.patch_size, 3, cfg.embed_dim)
        num_patches = self.patch_embed.num_patches
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, cfg.embed_dim))
        self.blocks = nn.ModuleList(
            [TransformerBlock(cfg.embed_dim, cfg.num_heads) for _ in range(cfg.depth)]
        )
        self.norm = nn.LayerNorm(cfg.embed_dim)
        self.predictor = IJEPAPredictor(cfg)

        self.tgt_patch_embed = copy.deepcopy(self.patch_embed)
        self.tgt_pos_embed = copy.deepcopy(self.pos_embed)
        self.tgt_blocks = copy.deepcopy(self.blocks)
        self.tgt_norm = copy.deepcopy(self.norm)
        for p in self._target_parameters():
            p.requires_grad = False

        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def _context_parameters(self):
        yield from self.patch_embed.parameters()
        yield self.pos_embed
        yield from self.blocks.parameters()
        yield from self.norm.parameters()

    def _target_parameters(self):
        yield from self.tgt_patch_embed.parameters()
        yield self.tgt_pos_embed
        yield from self.tgt_blocks.parameters()
        yield from self.tgt_norm.parameters()

    @torch.no_grad()
    def update_ema(self):
        m = self.cfg.ema_momentum
        for p_s, p_t in zip(self._context_parameters(), self._target_parameters()):
            p_t.data.mul_(m).add_(p_s.data, alpha=1.0 - m)

    def encode_context(self, x: torch.Tensor, keep_indices: Optional[torch.Tensor] = None) -> torch.Tensor:
        tokens = self.patch_embed(x) + self.pos_embed
        if keep_indices is not None:
            b = tokens.size(0)
            b_idx = torch.arange(b, device=tokens.device).unsqueeze(-1)
            tokens = tokens[b_idx, keep_indices]
        for blk in self.blocks:
            tokens = blk(tokens)
        return self.norm(tokens)

    @torch.no_grad()
    def encode_target(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.tgt_patch_embed(x) + self.tgt_pos_embed
        for blk in self.tgt_blocks:
            tokens = blk(tokens)
        return self.tgt_norm(tokens)

    @torch.no_grad()
    def extract_features(self, x: torch.Tensor, level: str = "l1") -> torch.Tensor:
        return self.encode_context(x, keep_indices=None).mean(dim=1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        b = x.size(0)
        cfg = self.cfg
        # Reuse coarse_grid=cfg.grid_size to get clean ctx/tgt indices without L2 leakage
        ctx_idx, tgt_idx, _ = sample_aligned_masks(
            b, cfg.grid_size, cfg.grid_size, cfg.mask_ratio, x.device
        )

        ctx_tokens = self.encode_context(x, keep_indices=ctx_idx)
        tgt_grid = self.encode_target(x)
        b_idx = torch.arange(b, device=x.device).unsqueeze(-1)
        tgt_feats = tgt_grid[b_idx, tgt_idx]

        pred_feats = self.predictor(ctx_tokens, ctx_idx, tgt_idx)
        loss = F.mse_loss(pred_feats, tgt_feats)
        return loss, {"loss": loss.item(), "loss_l1": loss.item()}