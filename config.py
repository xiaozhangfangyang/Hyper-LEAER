import argparse
from pathlib import Path
from typing import NamedTuple

import torch


class DatasetConfig(NamedTuple):
    seeds: tuple[int, ...]
    batch_size: int
    eval_batch_size: int
    repeats: int


DATASETS = {
    "SEE": DatasetConfig((3407,), 64, 128, 20),
    "DSEE": DatasetConfig((3005,), 64, 64, 20),
    "DriveGaze": DatasetConfig((3005,), 64, 64, 20),
    "NEFER": DatasetConfig((42, 2026, 3005), 32, 32, 1),
}
EPOCHS = 160
LEARNING_RATE = 3e-4
MIN_LEARNING_RATE = 3e-5
WEIGHT_DECAY = 0.05
LABEL_SMOOTHING = 0.05
DENSE_EPOCHS = 5


def parse_args(training=False):
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--frames", type=int, choices=(4, 8), default=4)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--repeats", type=int)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    if training:
        parser.add_argument("--output", type=Path, required=True)
        parser.add_argument("--epochs", type=int, default=EPOCHS)
    else:
        parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    config = DATASETS[args.dataset]
    args.eval_batch_size = config.eval_batch_size if args.batch_size is None else args.batch_size
    if args.batch_size is None:
        args.batch_size = config.batch_size
    if args.seed is None:
        args.seed = config.seeds[0]
    if args.repeats is None:
        args.repeats = config.repeats
    if args.frames == 8 and args.dataset != "DriveGaze":
        parser.error("only DriveGaze supports eight-frame clips")
    if args.dataset == "NEFER" and args.repeats != 1:
        parser.error("NEFER evaluates all annotated frames in a single pass")
    if training and args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.batch_size < 1 or args.repeats < 1 or args.workers < 0 or not 0 <= args.seed < 2**32:
        parser.error("invalid numeric argument")
    args.device = torch.device(args.device)
    return args
