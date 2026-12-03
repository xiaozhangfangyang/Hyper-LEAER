# Hyper-LEAER

PyTorch implementation of *Hyper-LEAER: Sparse Hypergraph Learning for Lightweight Event-Assisted Emotion Recognition*. The paper has been submitted to IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI) for peer review.

## Installation

```bash
pip install -r requirements.txt
```

## Data

For SEE, DSEE and DriveGaze, point `--data-root` to the directory containing the annotations and paired JPEG frames. Both modalities use the same filenames.

```text
<data-root>/
  emotion.json
  frame/<class>/<video>/00000.jpg
  event/<class>/<video>/00000.jpg
```

DriveGaze also supports its native `driveStatus.json`. For NEFER, extract `rgb_frames/`, `event_frames/` and the official `NEFER-main/annotations/expected_emotions/` lists under the same data root.

## Training and evaluation

```bash
python train.py --dataset SEE --data-root /path/to/SEE --output checkpoints/see.pt
python evaluate.py --dataset SEE --data-root /path/to/SEE --checkpoint checkpoints/see.pt
```

Choose `SEE`, `DSEE`, `DriveGaze` or `NEFER` with `--dataset`. For eight-frame DriveGaze clips, add `--frames 8` to both commands. Dataset defaults are in [config.py](config.py).

Training saves the checkpoint with the highest video-level UAR on the supplied testing split for SEE, DSEE and DriveGaze, or the official validation split for NEFER. Evaluation reports video-level WAR and UAR, plus macro-F1 for NEFER.

## License

Hyper-LEAER uses the [MIT License](LICENSE). The adapted StarNet block retains its [Apache 2.0 license](licenses/StarNet-Apache-2.0.txt).
