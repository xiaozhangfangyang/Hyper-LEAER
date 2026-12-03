import random
from statistics import mean, pstdev

import torch
from torch.utils.data import DataLoader

from config import DATASETS, parse_args
from data import build_dataset
from hyper_leaer import HyperLEAER


def clip_loader(dataset, batch_size, workers, device, seed=None, shuffle=False):
    generator = None if seed is None else torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=workers,
                      pin_memory=device.type == "cuda", generator=generator,
                      prefetch_factor=1 if workers else None)


@torch.inference_mode()
def video_metrics(model, loader, device, dataset):
    scores, targets = {}, {}
    for frames, events, labels, weights, names in loader:
        logits = model(frames.to(device, non_blocking=True), events.to(device, non_blocking=True))
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Non-finite predictions during evaluation")
        probabilities = logits.softmax(dim=1).cpu() * weights.float().unsqueeze(1)
        for name, label, probability in zip(names, labels.tolist(), probabilities):
            if name in scores:
                if label != targets[name]:
                    raise ValueError(f"Inconsistent labels for video {name}")
                scores[name].add_(probability)
            else:
                scores[name], targets[name] = probability.clone(), label

    classes = len(loader.dataset.class_names)
    confusion = torch.zeros(classes, classes, dtype=torch.float64)
    for name, probability in scores.items():
        prediction = probability.topk(classes).indices[0] if dataset == "SEE" else probability.argmax()
        confusion[targets[name], int(prediction)] += 1
    counts = confusion.sum(dim=1)
    if not counts.any():
        raise ValueError("The evaluation split is empty")
    present = counts > 0
    correct = confusion.diag()
    return {
        "WAR": (100 * correct.sum() / counts.sum()).item(),
        "UAR": (100 * correct[present] / counts[present]).mean().item(),
        "macro-F1": (200 * correct[present] / (counts + confusion.sum(dim=0))[present]).mean().item(),
    }


def evaluate(model, dataset, args):
    model.eval()
    if args.dataset == "NEFER":
        loader = clip_loader(dataset, args.eval_batch_size, args.workers, args.device)
        scores = video_metrics(model, loader, args.device, args.dataset)
        return {name: (score, 0.0) for name, score in scores.items()}
    results = []
    if args.dataset == "SEE":
        rng = random.Random(args.seed)
        for _ in range(args.repeats):
            seed = rng.randint(0, 100000)
            dataset.set_sampling_seed(seed)
            torch.manual_seed(seed)
            loader = clip_loader(dataset, args.eval_batch_size, args.workers, args.device)
            results.append(video_metrics(model, loader, args.device, args.dataset))
    else:
        rng = random.Random(DATASETS[args.dataset].seeds[0])
        state = random.getstate()
        try:
            for _ in range(args.repeats):
                seed = rng.randrange(2**31)
                random.seed(seed)
                loader = clip_loader(dataset, args.eval_batch_size, args.workers, args.device, seed)
                results.append(video_metrics(model, loader, args.device, args.dataset))
        finally:
            random.setstate(state)
    return {name: (mean(row[name] for row in results), pstdev(row[name] for row in results))
            for name in ("WAR", "UAR")}


def main():
    args = parse_args()
    data = build_dataset(args.data_root, args.dataset, "testing", frames=args.frames)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    for key, expected in [("dataset", args.dataset), ("frames", args.frames),
                          ("class_names", list(data.class_names))]:
        if key in checkpoint and checkpoint[key] != expected:
            raise ValueError(f"Checkpoint {key} differs from the requested dataset or clip setting")
    config = checkpoint.get("config", {})
    saved_classes = config.get("class_names", checkpoint.get("metadata", {}).get("labels"))
    if saved_classes is not None and list(saved_classes) != list(data.class_names):
        raise ValueError("Checkpoint class order differs from the annotation")
    weights = checkpoint.get("state_dict", checkpoint.get("model", checkpoint))
    model = HyperLEAER(num_classes=len(data.class_names), temporal_length=args.frames)
    model.load_weights(weights)
    metrics = evaluate(model.to(args.device), data, args)
    for name, (score, std) in metrics.items():
        spread = f" (SD {std:.2f})" if args.repeats > 1 else ""
        print(f"{name}: {score:.2f}%{spread}")


if __name__ == "__main__":
    main()
