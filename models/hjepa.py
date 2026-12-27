import copy
import math
from dataclasses import dataclass
from typing import Dict, Literal, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .losses import vicreg_anti_collapse
from .masks import sample_aligned_masks


@dataclass
class SpatialHJEPAConfig:
    mode: Literal["ema", "no_ema"] = "ema"
    img_size: int = 224
    patch_size: int = 16
    grid_size: int = 14
    coarse_grid: int = 7
    embed_dim: int = 384
    depth_l1: int = 6
    depth_l2: int = 2
    predictor_depth: int = 4
    num_heads: int = 6
    mask_ratio: float = 0.25
    ema_momentum: float = 0.996
    lambda_l1: float = 1.0
    lambda_l2: float = 0.5
    lambda_lift: float = 0.5
    lambda_var: float = 1.0
    lambda_cov: float = 0.04


class PatchEmbed(nn.Module):
    def __init__(self, img_size: int, patch_size: int, in_chans: int, embed_dim: int):
        super().__init__()
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.grid_size = img_size // patch_size
        self.num_patches = self.grid_size * self.grid_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


class Level1Encoder(nn.Module):
    def __init__(self, cfg: SpatialHJEPAConfig):
        super().__init__()
        self.patch_embed = PatchEmbed(cfg.img_size, cfg.patch_size, 3, cfg.embed_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.patch_embed.num_patches, cfg.embed_dim))
        self.blocks = nn.ModuleList(
            [TransformerBlock(cfg.embed_dim, cfg.num_heads) for _ in range(cfg.depth_l1)]
        )
        self.norm = nn.LayerNorm(cfg.embed_dim)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, x: torch.Tensor, keep_indices: Optional[torch.Tensor] = None) -> torch.Tensor:
        tokens = self.patch_embed(x) + self.pos_embed
        if keep_indices is not None:
            b = tokens.size(0)
            b_idx = torch.arange(b, device=tokens.device).unsqueeze(-1)
            tokens = tokens[b_idx, keep_indices]
        for blk in self.blocks:
            tokens = blk(tokens)
        return self.norm(tokens)


class Level2CoarseEncoder(nn.Module):
    def __init__(self, cfg: SpatialHJEPAConfig):
        super().__init__()
        self.grid2 = cfg.coarse_grid
        self.pos_embed = nn.Parameter(torch.zeros(1, self.grid2 * self.grid2, cfg.embed_dim))
        self.blocks = nn.ModuleList(
            [TransformerBlock(cfg.embed_dim, cfg.num_heads) for _ in range(cfg.depth_l2)]
        )
        self.norm = nn.LayerNorm(cfg.embed_dim)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, l1_grid: torch.Tensor) -> torch.Tensor:
        b, n, d = l1_grid.shape
        g1 = int(math.isqrt(n))
        x = l1_grid.transpose(1, 2).reshape(b, d, g1, g1)
        x = F.adaptive_avg_pool2d(x, (self.grid2, self.grid2))
        x = x.flatten(2).transpose(1, 2) + self.pos_embed
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)


class CoarseToFinePredictor(nn.Module):
    def __init__(self, cfg: SpatialHJEPAConfig):
        super().__init__()
        self.grid1 = cfg.grid_size
        self.grid2 = cfg.coarse_grid
        self.mask_token_l2 = nn.Parameter(torch.zeros(1, 1, cfg.embed_dim))
        self.mask_token_l1 = nn.Parameter(torch.zeros(1, 1, cfg.embed_dim))
        self.pos_l2 = nn.Parameter(torch.zeros(1, self.grid2 * self.grid2, cfg.embed_dim))
        self.pos_l1 = nn.Parameter(torch.zeros(1, self.grid1 * self.grid1, cfg.embed_dim))

        self.coarse_blocks = nn.ModuleList(
            [TransformerBlock(cfg.embed_dim, cfg.num_heads) for _ in range(max(2, cfg.predictor_depth // 2))]
        )
        self.cross_attn = nn.MultiheadAttention(cfg.embed_dim, cfg.num_heads, batch_first=True)
        self.cross_norm = nn.LayerNorm(cfg.embed_dim)
        self.fine_blocks = nn.ModuleList(
            [TransformerBlock(cfg.embed_dim, cfg.num_heads) for _ in range(cfg.predictor_depth)]
        )
        self.norm = nn.LayerNorm(cfg.embed_dim)
        nn.init.trunc_normal_(self.mask_token_l2, std=0.02)
        nn.init.trunc_normal_(self.mask_token_l1, std=0.02)

    def forward(
        self,
        ctx_l1: torch.Tensor,
        ctx_indices: torch.Tensor,
        target_indices: torch.Tensor,
        coarse_ctx: torch.Tensor,
        coarse_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        b, _, d = ctx_l1.shape
        b_idx = torch.arange(b, device=ctx_l1.device).unsqueeze(-1)

        # Stage 1: Predict coarse Level-2 latents
        coarse_canvas = coarse_ctx.clone()
        mask_tokens_2 = self.mask_token_l2.expand(b, coarse_canvas.size(1), d)
        coarse_canvas = torch.where(coarse_mask.unsqueeze(-1), mask_tokens_2, coarse_canvas) + self.pos_l2
        for blk in self.coarse_blocks:
            coarse_canvas = blk(coarse_canvas)
        pred_l2 = self.norm(coarse_canvas)

        # Stage 2: Predict fine Level-1 targets conditioned on Stage-1 coarse predictions
        fine_canvas = (self.mask_token_l1.expand(b, self.grid1 * self.grid1, d) + self.pos_l1).clone()
        fine_canvas[b_idx, ctx_indices] = ctx_l1 + self.pos_l1[0, ctx_indices]

        attn_out, _ = self.cross_attn(fine_canvas, pred_l2, pred_l2, need_weights=False)
        fine_canvas = self.cross_norm(fine_canvas + attn_out)
        for blk in self.fine_blocks:
            fine_canvas = blk(fine_canvas)
        fine_canvas = self.norm(fine_canvas)

        return pred_l2, fine_canvas[b_idx, target_indices]


class SpatialHJEPA(nn.Module):
    def __init__(self, cfg: SpatialHJEPAConfig):
        super().__init__()
        self.cfg = cfg
        self.enc_l1 = Level1Encoder(cfg)
        self.enc_l2 = Level2CoarseEncoder(cfg)
        self.predictor = CoarseToFinePredictor(cfg)

        if cfg.mode == "ema":
            self.tgt_l1 = copy.deepcopy(self.enc_l1)
            self.tgt_l2 = copy.deepcopy(self.enc_l2)
            for p in self.tgt_l1.parameters():
                p.requires_grad = False
            for p in self.tgt_l2.parameters():
                p.requires_grad = False
        else:
            self.tgt_l1 = None
            self.tgt_l2 = None

    @torch.no_grad()
    def update_ema(self):
        if self.cfg.mode != "ema":
            return
        m = self.cfg.ema_momentum
        for p_s, p_t in zip(self.enc_l1.parameters(), self.tgt_l1.parameters()):
            p_t.data.mul_(m).add_(p_s.data, alpha=1.0 - m)
        for p_s, p_t in zip(self.enc_l2.parameters(), self.tgt_l2.parameters()):
            p_t.data.mul_(m).add_(p_s.data, alpha=1.0 - m)

    @torch.no_grad()
    def extract_features(self, x: torch.Tensor, level: Literal["l1", "l2"] = "l1") -> torch.Tensor:
        """Returns global average-pooled representation for linear probe / k-NN."""
        z1 = self.enc_l1(x, keep_indices=None)
        if level == "l1":
            return z1.mean(dim=1)
        z2 = self.enc_l2(z1)
        return z2.mean(dim=1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        b = x.size(0)
        cfg = self.cfg
        ctx_idx, tgt_idx, coarse_mask = sample_aligned_masks(
            b, cfg.grid_size, cfg.coarse_grid, cfg.mask_ratio, x.device
        )

        ctx_l1 = self.enc_l1(x, keep_indices=ctx_idx)
        full_l1_student = self.enc_l1(x, keep_indices=None)
        coarse_student = self.enc_l2(full_l1_student)

        if cfg.mode == "ema":
            with torch.no_grad():
                tgt_grid_l1 = self.tgt_l1(x, keep_indices=None)
                tgt_grid_l2 = self.tgt_l2(tgt_grid_l1)
        else:
            tgt_grid_l1 = full_l1_student.detach()
            tgt_grid_l2 = coarse_student.detach()

        b_idx = torch.arange(b, device=x.device).unsqueeze(-1)
        tgt_l1_feats = tgt_grid_l1[b_idx, tgt_idx]

        pred_l2, pred_l1_targets = self.predictor(
            ctx_l1=ctx_l1,
            ctx_indices=ctx_idx,
            target_indices=tgt_idx,
            coarse_ctx=coarse_student,
            coarse_mask=coarse_mask,
        )

        # H-JEPA lifting consistency check
        lifted_grid = full_l1_student.clone()
        lifted_grid[b_idx, tgt_idx] = pred_l1_targets
        lifted_l2 = self.enc_l2(lifted_grid)

        loss_l1 = F.mse_loss(pred_l1_targets, tgt_l1_feats)
        loss_l2 = F.mse_loss(pred_l2, tgt_grid_l2)
        loss_lift = F.mse_loss(lifted_l2, tgt_grid_l2)

        total = cfg.lambda_l1 * loss_l1 + cfg.lambda_l2 * loss_l2 + cfg.lambda_lift * loss_lift
        logs = {
            "loss": total.item(),
            "loss_l1": loss_l1.item(),
            "loss_l2": loss_l2.item(),
            "loss_lift": loss_lift.item(),
        }

        if cfg.mode == "no_ema":
            var1, cov1 = vicreg_anti_collapse(full_l1_student.reshape(-1, cfg.embed_dim))
            var2, cov2 = vicreg_anti_collapse(coarse_student.reshape(-1, cfg.embed_dim))
            reg_loss = cfg.lambda_var * (var1 + var2) + cfg.lambda_cov * (cov1 + cov2)
            total = total + reg_loss
            logs["loss"] = total.item()
            logs["loss_reg"] = reg_loss.item()

        return total, logs