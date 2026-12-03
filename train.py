import math
import random
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from torch.nn import functional as F

from config import DENSE_EPOCHS, LABEL_SMOOTHING, LEARNING_RATE, MIN_LEARNING_RATE, WEIGHT_DECAY, parse_args
from data import build_dataset
from evaluate import clip_loader, evaluate
from hyper_leaer import HyperLEAER


def learning_rate(epoch, epochs):
    warmup = min(epochs, max(2, int(0.1 * epochs)))
    if epoch < warmup:
        return LEARNING_RATE * (epoch + 1) / warmup
    progress = (epoch - warmup) / max(1, epochs - warmup - 1)
    return MIN_LEARNING_RATE + (LEARNING_RATE - MIN_LEARNING_RATE) * (1 + math.cos(math.pi * progress)) / 2


def train_epoch(model, dataset, optimizer, args, epoch):
    if args.dataset in ("DSEE", "DriveGaze"):
        seed = args.seed + epoch
        random.seed(seed)
        torch.manual_seed(seed)
    else:
        seed = args.seed * 1000003 + epoch + 1
        if args.dataset == "SEE":
            seed %= 2**32
            dataset.set_sampling_seed(seed)
    loader = clip_loader(dataset, args.batch_size, args.workers, args.device, seed, shuffle=True)
    model.train()
    total_loss, total_weight = 0.0, 0.0
    for frames, events, labels, weights, _ in loader:
        frames = frames.to(args.device, non_blocking=True)
        events = events.to(args.device, non_blocking=True)
        labels = labels.to(args.device, non_blocking=True)
        logits = model(frames, events, dense_routing=epoch < DENSE_EPOCHS)
        if args.dataset == "NEFER":
            weights = weights.to(args.device, dtype=torch.float32, non_blocking=True)
            weighted = F.cross_entropy(logits, labels, label_smoothing=LABEL_SMOOTHING, reduction="none") * weights
            loss = weighted.mean() / dataset.mean_weight
            total_loss += weighted.detach().sum().item()
            total_weight += weights.sum().item()
        else:
            loss = F.cross_entropy(logits, labels, label_smoothing=LABEL_SMOOTHING)
            total_loss += loss.item() * len(labels)
            total_weight += len(labels)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite training loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return total_loss / total_weight


def save_weights(path, model, dataset, args):
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {"state_dict": model.state_dict(), "dataset": args.dataset, "frames": args.frames,
             "class_names": list(dataset.class_names)}
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
    try:
        torch.save(state, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    args = parse_args(training=True)

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    train_data = build_dataset(args.data_root, args.dataset, "training", frames=args.frames)
    eval_data = build_dataset(args.data_root, args.dataset, "testing", frames=args.frames)
    if train_data.class_names != eval_data.class_names:
        raise ValueError("Training and evaluation require the same class order")
    model = HyperLEAER(num_classes=len(train_data.class_names), temporal_length=args.frames).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    best_uar = -1.0
    for epoch in range(args.epochs):
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(epoch, args.epochs)
        loss = train_epoch(model, train_data, optimizer, args, epoch)
        progress = f"loss {loss:.4f}"
        if epoch >= args.epochs // 2:
            metrics = evaluate(model, eval_data, args)
            uar, _ = metrics["UAR"]
            progress += f"  UAR {uar:.2f}%"
            if uar > best_uar:
                save_weights(args.output, model, train_data, args)
                best_uar = uar
        print(progress, flush=True)


if __name__ == "__main__":
    main()
