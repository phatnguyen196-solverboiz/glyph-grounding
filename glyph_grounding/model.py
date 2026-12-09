"""Trainable RGB and command encoders with two fusion strategies."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .data import CELLS, PATCH, SIDE


VARIANTS = ("late", "target_only", "anchor_aux")
WIDTH = 24
WORD = 16
OFFSET_SIDE = 2 * SIDE - 1


class GlyphNet(nn.Module):
    def __init__(self, variant: str):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"Unknown model {variant}")
        self.variant = variant
        self.vision = nn.Sequential(
            nn.Conv2d(3, 12, kernel_size=3, padding=1), nn.GELU(),
            nn.AvgPool2d(2), nn.Flatten(), nn.Linear(12 * (PATCH // 2) ** 2, WIDTH), nn.LayerNorm(WIDTH), nn.GELU(),
        )
        self.words = nn.Embedding(12, WORD)
        self.anchor_keys = nn.Linear(WIDTH, 2 * WORD)
        if variant == "late":
            self.fusion = nn.Sequential(nn.Linear(CELLS * WIDTH + 3 * WORD, 64), nn.LayerNorm(64), nn.GELU(), nn.Linear(64, CELLS))
        else:
            self.relation = nn.Linear(WORD, OFFSET_SIDE ** 2, bias=False)
            rc = torch.stack(torch.meshgrid(torch.arange(SIDE), torch.arange(SIDE), indexing="ij"), dim=-1).reshape(CELLS, 2)
            relative = rc[None, :, :] - rc[:, None, :] + (SIDE - 1)
            self.register_buffer("relative_index", relative[:, :, 0] * OFFSET_SIDE + relative[:, :, 1], persistent=False)

    def encode(self, pixels: torch.Tensor) -> torch.Tensor:
        n = len(pixels)
        tiles = pixels.reshape(n * CELLS, 3, PATCH, PATCH).float() / 255.0
        return self.vision(tiles).reshape(n, CELLS, WIDTH)

    def predict(self, visual: torch.Tensor, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        word = self.words(tokens + tokens.new_tensor((0, 4, 8)))
        keys = self.anchor_keys(visual).reshape(len(tokens), CELLS, 2, WORD)
        anchor_logits = (keys * word[:, None, :2]).sum(dim=(2, 3)) / math.sqrt(WORD * 2)
        if self.variant == "late":
            target_logits = self.fusion(torch.cat((visual.flatten(1), word.flatten(1)), dim=1))
            return target_logits.log_softmax(-1), anchor_logits
        log_target_given_anchor = self.target_given_anchor(word[:, 2])
        marginal = torch.logsumexp(anchor_logits.log_softmax(-1)[:, :, None] + log_target_given_anchor, dim=1)
        return marginal, anchor_logits

    def target_given_anchor(self, direction_embedding: torch.Tensor) -> torch.Tensor:
        relative_scores = self.relation(direction_embedding)
        return relative_scores[:, self.relative_index].log_softmax(dim=-1)

    def forward(self, pixels: torch.Tensor, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.predict(self.encode(pixels), tokens)


def objective(target_log_prob: torch.Tensor, anchor_logits: torch.Tensor, target: torch.Tensor,
              anchor: torch.Tensor, variant: str) -> torch.Tensor:
    answer = F.nll_loss(target_log_prob, target)
    return answer if variant == "target_only" else answer + 0.4 * F.cross_entropy(anchor_logits, anchor)
