"""Matched training arms and intervention-based evaluation."""

import base64
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import torch

from .data import DIRECTIONS, OFFSETS, board_image, command, make_panels, query_rows
from .model import VARIANTS, GlyphNet, objective


DEFAULT_SEED = 1247
DEFAULT_STEPS = 300
DEFAULT_BOARDS = 900
DEFAULT_EVAL_BOARDS = 192


def train(seed: int, steps: int, board_count: int, output: Path) -> dict:
    panels = make_panels("train", board_count, seed)
    batch_count = min(board_count, 32)
    weights, history, train_times, parameters = {}, {}, {}, {}
    for variant in VARIANTS:
        torch.manual_seed(seed)
        model = GlyphNet(variant)
        parameters[variant] = sum(p.numel() for p in model.parameters())
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.01)
        sampling = torch.Generator().manual_seed(seed + 79)
        running = []
        trace = []
        start = perf_counter()
        for step in range(1, steps + 1):
            board_ids = torch.randint(board_count, (batch_count,), generator=sampling)
            probes = torch.rand(batch_count, 8, generator=sampling).argsort(dim=1)[:, :4]
            ids = (8 * board_ids[:, None] + probes).flatten()
            _, words, anchors, targets = query_rows(panels, ids)
            regions = model.encode(panels.pixels[board_ids]).repeat_interleave(4, dim=0)
            target_log_prob, anchor_logits = model.predict(regions, words)
            loss = objective(target_log_prob, anchor_logits, targets, anchors, variant)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.5, error_if_nonfinite=True)
            optimizer.step()
            running.append(float(loss.detach()))
            if step % 50 == 0 or step == steps:
                item = {"update": step, "mean_loss": round(sum(running) / len(running), 6)}
                trace.append(item)
                running.clear()
                print(f"{variant:12} {step:>4}/{steps} objective {item['mean_loss']:.4f}", flush=True)
        train_times[variant] = round(perf_counter() - start, 2)
        weights[variant] = model.state_dict()
        history[variant] = trace
    snapshot = {"format": 1, "config": {"seed": seed, "updates_per_arm": steps, "training_boards": board_count,
                                          "boards_per_update": batch_count, "queries_per_sampled_board": 4},
                "torch_version": str(torch.__version__), "train_seconds": train_times, "parameters": parameters,
                "history": history, "weights": weights}
    output.parent.mkdir(parents=True, exist_ok=True)
    pending = output.with_suffix(output.suffix + ".tmp")
    torch.save(snapshot, pending)
    pending.replace(output)
    return snapshot


def count(mask: torch.Tensor) -> dict:
    return {"correct": int(mask.sum()), "total": mask.numel()}


def metric_summary(target: torch.Tensor, predicted: torch.Tensor, anchor: torch.Tensor, predicted_anchor: torch.Tensor,
                   swapped_target: torch.Tensor, swapped_predicted: torch.Tensor, log_prob: torch.Tensor) -> dict:
    correct = (predicted == target).reshape(-1, 2, 4)
    opposite_pairs = correct[:, :, :2] & correct[:, :, 2:]
    same_direction_two_anchors = correct[:, 0] & correct[:, 1]
    swapped_correct = swapped_predicted == swapped_target
    return {"target_accuracy": count(correct), "anchor_accuracy": count(predicted_anchor == anchor),
            "opposite_direction_joint": count(opposite_pairs), "different_anchor_joint": count(same_direction_two_anchors),
            "whole_board_accuracy": count(correct.flatten(1).all(dim=1)), "swapped_accuracy": count(swapped_correct),
            "swap_joint_fidelity": count(correct.flatten() & swapped_correct),
            "mean_target_nll": round(float(-log_prob.gather(1, target[:, None]).mean()), 6),
            "by_direction": {name: count(correct[:, :, i]) for i, name in enumerate(DIRECTIONS)}}


@torch.inference_mode()
def predictions(model: GlyphNet, pixels: torch.Tensor, words: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    log_prob, at = [], []
    for start in range(0, len(pixels), 48):
        visual = model.encode(pixels[start:start + 48]).repeat_interleave(8, dim=0)
        batch_start = start * 8
        target_logits, anchor_logits = model.predict(visual, words[batch_start:batch_start + len(visual)])
        log_prob.append(target_logits)
        at.append(anchor_logits.argmax(dim=-1))
    return torch.cat(log_prob), torch.cat(at)


@torch.inference_mode()
def evaluate(snapshot: dict, board_count: int, panel_seed: int | None = None) -> dict:
    if snapshot.get("format") != 1:
        raise ValueError("Unsupported Glyph Grounding checkpoint format.")
    seed = snapshot["config"]["seed"] if panel_seed is None else panel_seed
    models = {key: GlyphNet(key).eval() for key in VARIANTS}
    for key, model in models.items():
        model.load_state_dict(snapshot["weights"][key])
    results = {"run": {key: value for key, value in snapshot.items() if key != "weights"}, "splits": {}, "examples": {}}
    if panel_seed is not None:
        results["panel_seed"] = panel_seed
    for split in ("seen", "unseen"):
        panels = make_panels(split, board_count, seed)
        _, words, anchors, targets = query_rows(panels, torch.arange(board_count * 8))
        swapped_pixels = panels.swapped()
        swapped_targets = anchors.reshape(board_count, 2, 4).flip(dims=[1]).flatten() + torch.tensor(OFFSETS)[words[:, 2]]
        results["splits"][split] = {"board_count": board_count, "methods": {}}
        if panel_seed is not None:
            fingerprint = sha256()
            for array in (panels.pixels, panels.pairs, panels.positions):
                fingerprint.update(bytes(array.flatten().tolist()))
            results["splits"][split]["panel_sha256"] = fingerprint.hexdigest()
        example_count = min(4, board_count)
        examples = examples_from(panels, swapped_pixels, anchors, targets, swapped_targets, example_count)
        for key, model in models.items():
            log_prob, predicted_anchor = predictions(model, panels.pixels, words)
            swapped_log_prob, _ = predictions(model, swapped_pixels, words)
            targets_pred = log_prob.argmax(dim=-1)
            swapped_pred = swapped_log_prob.argmax(dim=-1)
            metrics = metric_summary(
                targets, targets_pred, anchors, predicted_anchor, swapped_targets, swapped_pred, log_prob)
            if key != "late":
                conditional = model.target_given_anchor(model.words(words[:, 2] + 8))[torch.arange(len(words)), anchors]
                metrics["oracle_anchor_target_accuracy"] = count(conditional.argmax(-1) == targets)
                metrics["oracle_anchor_target_nll"] = round(float(-conditional.gather(1, targets[:, None]).mean()), 6)
            results["splits"][split]["methods"][key] = metrics
            for example_index, example in enumerate(examples):
                start = example_index * 8
                normal = log_prob[start:start + 8].exp()
                swapped = swapped_log_prob[start:start + 8].exp()
                for command_index, row in enumerate(example["queries"]):
                    row["methods"][key] = {"original": normal[command_index].tolist(), "swapped": swapped[command_index].tolist()}
        results["examples"][split] = examples
    return results


def image_string(pixels: torch.Tensor) -> str:
    channels_last = board_image(pixels).permute(1, 2, 0).flatten()
    return base64.b64encode(bytes(channels_last.tolist())).decode("ascii")


def examples_from(panels, swapped_pixels, anchors, targets, swapped_targets, example_count):
    samples = []
    for i in range(example_count):
        rows = []
        for j in range(8):
            index = i * 8 + j
            pair = int(panels.pairs[i, j // 4])
            rows.append({"text": command(pair, j % 4), "anchor": int(anchors[index]), "target": int(targets[index]),
                         "swapped_target": int(swapped_targets[index]), "methods": {}})
        samples.append({"id": i + 1, "original": image_string(panels.pixels[i]), "swapped": image_string(swapped_pixels[i]), "queries": rows})
    return samples


def describe(results: dict) -> None:
    print(f"{'Split':8} {'Model':12} {'Tile acc':>9} {'Anchor':>9} {'Opposite pair':>14} {'Swap fidelity':>15}")
    for split, report in results["splits"].items():
        for key, metrics in report["methods"].items():
            def pct(metric):
                item = metrics[metric]
                return f"{item['correct'] / item['total']:.1%}"

            print(f"{split:8} {key:12} {pct('target_accuracy'):>9} {pct('anchor_accuracy'):>9} "
                  f"{pct('opposite_direction_joint'):>14} {pct('swap_joint_fidelity'):>15}")
