"""CLI for training, replaying, and inspecting the panel experiment."""

import argparse
import json
from pathlib import Path

import torch

from .data import command, encode_command, make_panels
from .experiment import DEFAULT_BOARDS, DEFAULT_EVAL_BOARDS, DEFAULT_SEED, DEFAULT_STEPS, describe, evaluate, train
from .model import VARIANTS, GlyphNet


CHECKPOINT = Path("runs/glyph.pt")


def positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer.")
    return number


def write_results(results, metrics_path, report_path):
    if metrics_path:
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if report_path:
        from .report import write_report

        write_report(results, report_path)


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate a pixel-to-tile visual grounding model.")
    parser.add_argument("--threads", type=positive, default=1)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="train three matched models")
    training.add_argument("--seed", type=int, default=DEFAULT_SEED)
    training.add_argument("--steps", type=positive, default=DEFAULT_STEPS)
    training.add_argument("--boards", type=positive, default=DEFAULT_BOARDS)
    evaluation = commands.add_parser("evaluate", help="run held-out scene and RGB-swap benchmarks")
    evaluation.add_argument("--boards", type=positive, default=DEFAULT_EVAL_BOARDS, help="boards per split")
    evaluation.add_argument("--metrics", type=Path)
    evaluation.add_argument("--report", type=Path)
    predict = commands.add_parser("predict", help="run a command on a replayable test panel")
    predict.add_argument("text")
    predict.add_argument("--split", choices=("seen", "unseen"), default="unseen")
    predict.add_argument("--panel", type=positive, default=1)
    predict.add_argument("--boards", type=positive, default=DEFAULT_EVAL_BOARDS, help="match the evaluation board count")
    predict.add_argument("--swap", action="store_true")
    predict.add_argument("--model", choices=VARIANTS, default="anchor_aux")
    for child in (training, evaluation, predict):
        child.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    for child in (evaluation, predict):
        child.add_argument("--panel-seed", type=int, help="generate panels independently of the training seed")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    if args.command == "train":
        train(args.seed, args.steps, args.boards, args.checkpoint)
        return
    if not args.checkpoint.is_file():
        parser.error(f"No trained checkpoint at {args.checkpoint}. Run `python -m glyph_grounding train`.")
    if args.command == "evaluate":
        paths = [path.resolve() for path in (args.checkpoint, args.metrics, args.report) if path]
        if len(paths) != len(set(paths)):
            parser.error("Checkpoint, metrics, and report paths must be distinct.")
    snapshot = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    if args.command == "evaluate":
        results = evaluate(snapshot, args.boards, args.panel_seed)
        describe(results)
        write_results(results, args.metrics, args.report)
        return
    if args.panel > args.boards:
        parser.error(f"Panel must be between 1 and {args.boards}.")
    try:
        tokens = encode_command(args.text)
    except ValueError as error:
        parser.error(str(error))
    seed = snapshot["config"]["seed"] if args.panel_seed is None else args.panel_seed
    panels = make_panels(args.split, args.boards, seed)
    pair = int(tokens[0]) * 4 + int(tokens[1])
    anchor_pairs = panels.pairs[args.panel - 1].tolist()
    if pair not in anchor_pairs:
        valid = " or ".join(command(anchor, int(tokens[2])) for anchor in anchor_pairs)
        parser.error(f"This test panel has two designated anchors. Try {valid}")
    pixels = panels.swapped() if args.swap else panels.pixels
    model = GlyphNet(args.model).eval()
    model.load_state_dict(snapshot["weights"][args.model])
    with torch.inference_mode():
        prediction, _ = model(pixels[args.panel - 1:args.panel], tokens[None])
    probability = prediction.exp()[0]
    found = int(probability.argmax())
    result = {"command": args.text, "panel": args.panel, "split": args.split, "swapped": args.swap,
              "tile": found + 1, "row": found // 4 + 1, "column": found % 4 + 1,
              "tile_probabilities": [round(x, 6) for x in probability.tolist()]}
    if args.panel_seed is not None or args.boards != DEFAULT_EVAL_BOARDS:
        result.update(panel_seed=seed, board_count=args.boards)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
