import csv
import hashlib
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


DRIVE_STATES = ("excited", "mistake", "angry", "brake", "tired", "distracted", "focus")
NEFER_CLASSES = ("Anger", "Contempt", "Disgust", "Fear", "Happiness", "Sadness", "Surprise")


def _read_clip(paths):
    images = []
    for path in paths:
        with Image.open(path) as image:
            image = image.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
            images.append(np.asarray(image, dtype=np.uint8))
    return torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).contiguous().float()


def _stratified_indices(first, stop, count, rng):
    length = min(stop - first, 32)
    start = rng.randint(first, stop - length)
    bins = min(length, count)
    indices = [start + rng.randrange(i * length // bins, (i + 1) * length // bins)
               for i in range(bins)]
    return [indices[i % bins] for i in range(count)]


def _strided_indices(first, stop, count):
    length = stop - first
    span = 1 + (count - 1) * count
    start = random.randrange(length - span + 1 if length >= span else length)
    return [first + (start + i * count) % length for i in range(count)]


@dataclass(frozen=True)
class Segment:
    video: str
    category: str
    label: int
    first: int
    stop: int


class PairedVideos(Dataset):
    mean_weight = 1.0

    def __init__(self, root, dataset, split, frames):
        self.root = root
        self.dataset = dataset
        self.frames = frames
        annotation = root / "emotion.json"
        if dataset == "DriveGaze" and not annotation.is_file():
            annotation = root / "driveStatus.json"
        with annotation.open(encoding="utf-8-sig") as stream:
            description = json.load(stream)
        self.class_names = (description.get("labels", list(DRIVE_STATES)) if dataset == "DriveGaze"
                            else description["labels"])
        classes = {name.casefold(): i for i, name in enumerate(self.class_names)}
        if len(classes) != 7 or len(self.class_names) != 7:
            raise ValueError(f"Expected seven distinct classes in {annotation}")
        self.segments = []
        self.indices = None
        self.inclusive_end = (dataset == "DriveGaze" and annotation.name == "emotion.json"
                              and "labels" in description)
        self.paired_stops = {}
        for video, entry in description.get("database", description).items():
            if entry["subset"] != split:
                continue
            metadata = entry["annotations"]
            parts = video.split("_")
            if dataset == "DriveGaze":
                token = parts[6] if len(parts) > 6 else ""
                reported = str(metadata.get("label", ""))
                category = token if token.casefold() in classes else reported
                if (reported.casefold() in classes and category.casefold() != reported.casefold()):
                    raise ValueError(f"Conflicting driving-state labels for {video}")
                if token.casefold() not in classes and not self.inclusive_end:
                    category = category.casefold()
            else:
                category = parts[-4] if dataset == "DSEE" else parts[6]
                if dataset == "DSEE" and metadata.get("label") in self.class_names and metadata["label"] != category:
                    raise ValueError(f"Conflicting expression labels for {video}")
            first, end = metadata["segment"]
            stop = end + int(self.inclusive_end)
            if first < 0 or first >= stop:
                raise ValueError(f"Empty or invalid segment for {video}")
            self.segments.append(Segment(video, category, classes[category.casefold()], first, stop))
        if not self.segments:
            raise ValueError(f"No {split!r} samples in {annotation}")

    def __len__(self):
        return len(self.segments)

    def set_sampling_seed(self, seed):
        if self.dataset != "SEE":
            raise ValueError("Fixed stratified sampling applies to SEE.")
        rng = random.Random(seed)
        self.indices = [_stratified_indices(s.first, s.stop, self.frames, rng) for s in self.segments]

    def _stop(self, segment):
        if not self.inclusive_end:
            return segment.stop
        if segment.video not in self.paired_stops:
            stop = segment.stop
            for modality in ("frame", "event"):
                directory = self.root / modality / segment.category / segment.video
                tail = max((int(p.stem) for p in directory.glob("*.jpg")
                            if re.fullmatch(r"[0-9]{5}", p.stem)), default=-1)
                stop = min(stop, tail + 1)
            if stop <= segment.first:
                raise ValueError(f"No paired frames for {segment.video}")
            self.paired_stops[segment.video] = stop
        return self.paired_stops[segment.video]

    def __getitem__(self, index):
        segment = self.segments[index]
        if self.dataset == "SEE":
            indices = (self.indices[index] if self.indices is not None else
                       _stratified_indices(segment.first, segment.stop, self.frames, random))
        else:
            indices = _strided_indices(segment.first, self._stop(segment), self.frames)
        names = [Path(segment.category) / segment.video / f"{i:05d}.jpg" for i in indices]
        frame = _read_clip(self.root / "frame" / name for name in names)
        event = _read_clip(self.root / "event" / name for name in names)
        if self.dataset == "SEE":
            frame.div_(255).sub_(0.22616537).div_(0.118931554)
            event.div_(255).sub_(0.504413).div_(0.06928615)
        else:
            frame.mul_(2 / 255).sub_(1)
            event.mul_(2 / 255).sub_(1)
        return frame, event, segment.label, 1, segment.video


def _nefer_sequences(root, annotation_dir, split, modality):
    folders = (("gopro_frame", "gopro_frames", "rgb_frames") if modality == "gopro"
               else ("event_frame", "event_frame_NEW", "event_frames"))
    sequences = {}
    folder = None
    path = annotation_dir / f"{split}_{modality}.csv"
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.reader(stream):
            if not row:
                continue
            subject, sequence, relative, label = (value.strip() for value in row)
            parts = Path(relative.replace("\\", "/")).parts
            if len(parts) < 4 or parts[-3:-1] != (subject, sequence) or label not in NEFER_CLASSES:
                raise ValueError(f"Invalid annotation in {path}: {row}")
            match = re.fullmatch(r"frame_(\d+)\.png", parts[-1], re.IGNORECASE)
            if not match:
                raise ValueError(f"Invalid NEFER frame name: {parts[-1]}")
            if folder is None:
                candidates = [root / name for name in dict.fromkeys((parts[-4], *folders))]
                candidates += [p / parts[-4] for p in candidates]
                folder = next((p for p in candidates if (p / subject / sequence).is_dir()), None)
                if folder is None:
                    raise FileNotFoundError(f"No {modality} directory for {subject}/{sequence} under {root}")
            video_label, images = sequences.setdefault((subject, sequence), (label, {}))
            frame_index = int(match[1])
            if video_label != label or frame_index in images:
                raise ValueError(f"Inconsistent sequence in {path}: {subject}/{sequence}")
            images[frame_index] = folder / subject / sequence / parts[-1]
    return sequences


def _nefer_windows():
    for start in range(0, 44, 4):
        yield tuple(range(start, start + 4)), 4
    yield (44, 45, 46, 47), 3
    for context in range(44, 48):
        yield (context, 48, 49, 50), 1


class NEFER(Dataset):
    class_names = list(NEFER_CLASSES)

    def __init__(self, root, split):
        annotation_dir = root / "annotations" / "expected_emotions"
        if not annotation_dir.is_dir():
            annotation_dir = root / "NEFER-main" / "annotations" / "expected_emotions"
        rgb = _nefer_sequences(root, annotation_dir, split, "gopro")
        events = _nefer_sequences(root, annotation_dir, split, "event")
        if not rgb or len(rgb) != len(events):
            raise ValueError(f"Incomplete {split} NEFER sequence lists")
        self.videos = []
        pair_ids = []
        for (subject, gopro), (event_subject, recording) in zip(sorted(rgb), sorted(events)):
            label, images = rgb[subject, gopro]
            event_label, event_images = events[event_subject, recording]
            if (subject != event_subject or label != event_label or images.keys() != event_images.keys()
                    or set(images) != set(range(51))):
                raise ValueError(f"Unaligned NEFER sequences: {subject}/{gopro}, {event_subject}/{recording}")
            pair_ids.append("|".join((subject, gopro, recording, label)))
            self.videos.append((f"{subject}/{gopro}/{recording}", self.class_names.index(label),
                                images, event_images))
        signatures = {"train": "6fd59ce0be30ce1b093907eca1a0ebc52584edac3b7678f6f39673bbab28ac1f",
                      "validation": "55bc6eb55e649736d8439a56fc2724daacf22ec24747b62220eb0381b784e9a8"}
        if hashlib.sha256("\n".join(sorted(pair_ids)).encode()).hexdigest() != signatures[split]:
            raise ValueError(f"NEFER {split} pairings differ from the official expected-emotions split")
        self.windows = list(_nefer_windows())
        self.mean_weight = sum(weight for _, weight in self.windows) / len(self.windows)

    def __len__(self):
        return len(self.videos) * len(self.windows)

    def __getitem__(self, index):
        video_index, window_index = divmod(index, len(self.windows))
        name, label, images, event_images = self.videos[video_index]
        indices, weight = self.windows[window_index]
        frame = _read_clip(images[i] for i in indices).div_(127.5).sub_(1)
        event = _read_clip(event_images[i] for i in indices).div_(127.5).sub_(1)
        return frame, event, label, weight, name


def build_dataset(root, dataset, split, frames=4):
    root = Path(root).expanduser()
    if frames != 4 and (dataset != "DriveGaze" or frames != 8):
        raise ValueError("Use four frames per clip, or eight for DriveGaze.")
    if dataset == "NEFER":
        split = {"training": "train", "testing": "validation"}.get(split, split)
        if split not in ("train", "validation"):
            raise ValueError("NEFER uses the train and validation splits.")
        return NEFER(root, split)
    if dataset not in ("SEE", "DSEE", "DriveGaze"):
        raise ValueError(f"Unknown dataset: {dataset}")
    return PairedVideos(root, dataset, split, frames)
