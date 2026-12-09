"""Synthetic image generation, command tokenization, and exact target oracles."""

import re
from dataclasses import dataclass

import torch


SIDE = 4
PATCH = 8
CELLS = SIDE * SIDE
COLORS = ("amber", "mint", "rose", "blue")
SHAPES = ("ring", "diamond", "cross", "bars")
DIRECTIONS = ("north", "east", "south", "west")
OFFSETS = (-SIDE, 1, SIDE, -1)
INTERIOR = (5, 6, 9, 10)
SEEN = tuple(index for index in range(16) if index // 4 != index % 4)
UNSEEN = tuple(index for index in range(16) if index // 4 == index % 4)
SPLITS = {"train": (1109, SEEN), "seen": (2333, SEEN), "unseen": (4703, UNSEEN)}


def command(pair: int, direction: int) -> str:
    return f"Select the tile {DIRECTIONS[direction]} of the {COLORS[pair // 4]} {SHAPES[pair % 4]}."


def encode_command(text: str) -> torch.Tensor:
    pattern = r"select the tile (north|east|south|west) of the (amber|mint|rose|blue) (ring|diamond|cross|bars)\.?"
    match = re.fullmatch(pattern, " ".join(text.lower().split()))
    if match is None:
        raise ValueError("Expected ‘Select the tile <direction> of the <color> <shape>.’")
    direction, color, shape = match.groups()
    return torch.tensor((COLORS.index(color), SHAPES.index(shape), DIRECTIONS.index(direction)))


@dataclass(frozen=True)
class Panels:
    pixels: torch.Tensor  # [board, row-major cell, channel, height, width]
    pairs: torch.Tensor  # [board, queried anchor index], for auditing
    positions: torch.Tensor  # [board, queried anchor index], oracle only
    tile_pairs: torch.Tensor  # rendering metadata, excluded from model inputs

    def swapped(self) -> torch.Tensor:
        first, second = self.positions.unbind(dim=1)
        index = torch.arange(len(first))
        result = self.pixels.clone()
        result[index, first] = self.pixels[index, second]
        result[index, second] = self.pixels[index, first]
        return result


def render(tiles: torch.Tensor, rng: torch.Generator) -> torch.Tensor:
    n = len(tiles)
    axis = torch.arange(PATCH, dtype=torch.float32) - (PATCH - 1) / 2
    jitter = (torch.rand(n, CELLS, 2, 1, 1, generator=rng) - 0.5) * 1.3
    y = axis[None, None, :, None] + jitter[:, :, 0]
    x = axis[None, None, None, :] + jitter[:, :, 1]
    radius = x.square() + y.square()
    ring = (radius <= 8.7) & (radius >= 2.2)
    diamond = x.abs() + y.abs() <= 3.05
    cross = ((x.abs() <= 0.75) & (y.abs() <= 3.1)) | ((y.abs() <= 0.75) & (x.abs() <= 3.1))
    bars = ((x.abs() - 1.55).abs() <= 0.65) & (y.abs() <= 2.65)
    shapes = torch.stack((ring, diamond, cross, bars), dim=2)
    glyph = shapes.gather(2, (tiles % 4)[:, :, None, None, None].expand(n, CELLS, 1, PATCH, PATCH))
    palette = torch.tensor(((224, 151, 45), (63, 211, 169), (232, 77, 124), (82, 143, 244)), dtype=torch.float32)
    ink = palette[tiles // 4, :, None, None]
    exposure = 0.68 + 0.58 * torch.rand(n, CELLS, 1, 1, 1, generator=rng)
    backdrop = torch.tensor((22, 28, 37))[None, None, :, None, None]
    noise = 5.0 * torch.randn(n, CELLS, 3, PATCH, PATCH, generator=rng)
    image = torch.where(glyph, ink, backdrop) * exposure + noise
    return image.round().clamp(0, 255).to(torch.uint8)


def make_panels(split: str, count: int, seed: int) -> Panels:
    if split not in SPLITS or count < 1:
        raise ValueError("Expected a known split and a positive panel count.")
    offset, allowed = SPLITS[split]
    rng = torch.Generator().manual_seed(seed * 10_007 + offset)
    pair_order = torch.rand(count, len(allowed), generator=rng).argsort(dim=1)[:, :2]
    pairs = torch.tensor(allowed)[pair_order]
    place_order = torch.rand(count, len(INTERIOR), generator=rng).argsort(dim=1)[:, :2]
    positions = torch.tensor(INTERIOR)[place_order]
    symbols = torch.arange(16)[None, :].expand(count, -1)
    fillers = symbols[(symbols != pairs[:, :1]) & (symbols != pairs[:, 1:])].reshape(count, -1)
    picks = torch.randint(fillers.shape[1], (count, CELLS), generator=rng)
    tiles = fillers.gather(1, picks).scatter(1, positions, pairs)
    return Panels(render(tiles, rng), pairs, positions, tiles)


def query_rows(panels: Panels, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Map row IDs to a board, three token IDs, anchor label, and target label."""
    board_id = ids // 8
    direction = ids % 4
    anchor_id = ids // 4 % 2
    pair = panels.pairs[board_id, anchor_id]
    anchor = panels.positions[board_id, anchor_id]
    words = torch.stack((pair // 4, pair % 4, direction), dim=-1)
    return board_id, words, anchor, anchor + torch.tensor(OFFSETS)[direction]


def board_image(pixels: torch.Tensor) -> torch.Tensor:
    return pixels.reshape(SIDE, SIDE, 3, PATCH, PATCH).permute(2, 0, 3, 1, 4).reshape(3, SIDE * PATCH, SIDE * PATCH)
