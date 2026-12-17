# MusicConRec — GTZAN Genre Probing

Evaluate the genre information in frozen MusicConRec embeddings using GTZAN.
This is the companion project to the NSynth pitch and instrument-family probes.

## Layout

```text
gtzan_genre_probe/
├── dataset/                  # Supply original GTZAN tracks
├── training_results/         # Feature cache and experiment outputs
├── src/
│   ├── dataset.py            # WAV loading, resampling and segmentation
│   ├── splits.py             # Track discovery, split strategies and manifest
│   ├── models.py             # Frozen MusicConRec + genre probe
│   ├── features.py           # Clip embeddings, track pooling and cache
│   ├── train.py              # Training, validation, testing
│   ├── reporting.py          # Metrics, plots and confusion matrix
│   └── main.py
├── tests/
├── config.yaml
├── train.py
└── requirements.txt
```

## 1. Prepare the dataset

GTZAN contains 1,000 approximately 30-second recordings in ten genres.
Place the **original audio tracks**, not precomputed feature CSVs or generated
3-second clips, into `dataset/`:

```text
dataset/
└── genres_original/          # also accepts genres/ or genre folders directly
    ├── blues/
    │   ├── blues.00000.wav
    │   └── ...
    ├── classical/
    ├── country/
    ├── disco/
    ├── hiphop/
    ├── jazz/
    ├── metal/
    ├── pop/
    ├── reggae/
    └── rock/
```

The Kaggle-style `Data/genres_original/` layout is also accepted. Point
`dataset.root` to your actual genre root if it has another wrapper folder.
Both the GTZAN dataset and MusicConRec model weights must be supplied separately.

The audio loader detects unreadable files before splitting and saves
their names and reasons in `excluded_tracks.json`. Set
`dataset.skip_unreadable: false` to fail on the first damaged file.

## 2. Setup (local or Vast.ai)

Run from the extracted project root. Python 3.10–3.12 is recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows PowerShell, use `python -m venv .venv` and
`.venv\Scripts\Activate.ps1` instead.

For GPU acceleration, install a matched CUDA-enabled PyTorch and TorchAudio
build suited to your machine using https://pytorch.org/get-started/locally/
before installing the remaining requirements. The script uses CUDA if available.
Log into Hugging Face with `hf auth login` (older versions:
`huggingface-cli login`) or set `HF_TOKEN` if the repository requires it.
Do not store your token in the project. MusicConRec uses custom remote code;
only enable `trust_remote_code` for repositories you trust.

## 3. Run experiments

From the project root:

```bash
# Reconstruction-only MusicConRec, 128-D audio embedding
python3 train.py --variant without_chord_beat --probe audio

# Chord-beat MusicConRec, 128-D audio embedding
python3 train.py --variant with_chord_beat --probe audio

# Chord-beat MusicConRec, concatenated 256-D input
python3 train.py --variant with_chord_beat --probe audio_projected

# BOTH checkpoints, THREE probes, identical train/valid/test split
python3 train.py --variant both --probe both

# Only audio embeddings, compare the two checkpoint variants
python3 train.py --variant both --probe audio

# One-epoch check
python3 train.py --variant without_chord_beat --probe audio --epochs 1
```

The configured default is the reconstruction-only audio probe. The
`--variant both --probe both` command runs the standard three comparisons.
It intentionally skips the concatenated probe for the reconstruction-only
checkpoint, which may not expose a projected vector. If your reconstruction-only
checkpoint actually returns a projected vector, you can explicitly select
`--variant without_chord_beat --probe audio_projected`.

The `audio_embedding` and `projected_embedding` output keys are configurable
in `config.yaml`. The exact projected key is checkpoint-dependent: if it differs,
set `model.projected_embedding_key` to the appropriate key. The extractor
validates the output shapes and reports available keys instead of silently
substituting a different feature.

Checkpoints match the NSynth project:

- `without_chord_beat/reconstruction_best`
- `with_chord_beat/stage2_best`

## 4. Representation and probe architecture

- Convert each track to mono and 24 kHz (configured for the MusicConRec
  EnCodec 24 kHz backbone). Verify the sample rate with your exported checkpoint.
- Use up to 30 seconds per track and non-overlapping 5-second windows.
  A short track is padded; a trailing partial window is included when it
  contains at least half a window and then padded. A shorter tail is dropped.
- Compute a frozen MusicConRec embedding for each window; average the
  128-D audio embeddings across that track. If projected embeddings are needed,
  average those separately. Concatenate the two means for the 256-D probe.
- Train one classifier on each track vector; evaluate one genre per track,
  not one genre per window. Every blend of window features comes only from
  its original track.
- Default classifier: Linear(128 or 256, 512), ReLU, Dropout(0.2), Linear(512, 10).
  Cross-entropy, Adam, LR 0.001, weight decay 0.0001, 20 epochs, seed 42.
- Select the best checkpoint by validation accuracy; use validation loss to
  break ties, then evaluate on test. The ten-genre macro F1 includes all ten classes.
- Embedding components are optionally cached under
  `training_results/feature_cache/` and reused for different probes and epochs.
  Cache keys include model checkpoint/revision, track list and file size/mtime,
  preprocessing settings and output keys. Use `--no-cache` or delete cached
  embeddings after replacing weights or audio in place. Pin `model.revision`
  to a commit SHA for reliable reproducibility.

## 5. Splits and evaluation protocol

**Quick default:** deterministic stratified 70% train / 15% validation /
15% test at the original track level. All windows from a track stay in
the same split. The seed and actual split manifest are saved.

GTZAN is known to contain repeated music, artist overlap, distorted examples
and inaccurate labels. A random split is useful for development, but is not
guaranteed artist- or content-disjoint and can inflate reported accuracy.
Use a published fault-filtered partition for thesis comparisons, and explicitly
identify the split protocol in any results.

**Fault-filtered protocol:** obtain `train_filtered.txt`, `valid_filtered.txt`
and `test_filtered.txt` from https://github.com/boblsturm/GTZAN and place the
three plain-text files in `dataset/splits/`. The project reads those files
as relative track paths, preserving the provided assignments.

```bash
python3 train.py --variant both --probe both --split filtered
```

Missing tracks raise an error, except already logged unreadable files, which
are skipped when configured. Tracks not listed by the partition are also logged
as omitted. All train genres must be represented.

**Custom manifest:** create a CSV with the header `track,split` and one
relative genre-path per row, for example:

```csv
track,split
blues/blues.00000.wav,train
blues/blues.00001.wav,valid
blues/blues.00002.wav,test
```

The example is just a format demonstration; supply all desired tracks
and all ten training genres. Use either a custom artist-disjoint partition
or replay a prior experiment's saved `split_manifest.csv`.

```bash
python3 train.py --variant both --probe both --manifest dataset/split_manifest.csv
```

Relative manifest and dataset paths are interpreted relative to the YAML file.
The same split is shared by all experiments within one invocation.

Sources:
- GTZAN overview: https://www.tensorflow.org/datasets/catalog/gtzan
- GTZAN faults and partitions: https://github.com/boblsturm/GTZAN
- Sturm, B. L., “The GTZAN dataset: Its contents, its faults, their effects
  on evaluation, and its future use,” https://arxiv.org/abs/1306.1461

## 6. Outputs

Results are separated by checkpoint variant. Each invocation uses a unique
timestamp, and a multi-variant invocation shares that timestamp and partition
across both folders:

```text
training_results/
├── feature_cache/
├── without_chord_beat/
│   └── <timestamp>/
│       ├── config.yaml
│       ├── split_manifest.csv
│       ├── excluded_tracks.json
│       ├── summary.csv
│       ├── summary.json
│       └── audio/
├── with_chord_beat/
│   └── <timestamp>/
│       ├── config.yaml
│       ├── split_manifest.csv
│       ├── excluded_tracks.json
│       ├── summary.csv
│       ├── summary.json
│       ├── audio/
│       └── audio_projected/
└── comparisons/            # Only when --variant both is used
    └── <timestamp>/
        ├── config.yaml
        ├── split_manifest.csv
        ├── excluded_tracks.json
        ├── summary.csv
        └── summary.json
```

The feature cache is shared; the cache key already includes the selected
checkpoint. Existing results in the old genre/ folder are not moved or deleted.

Each probe's folder contains:

- `training_curves.png`: train/validation loss and accuracy
- `confusion_matrix.png`: annotated 10×10 test counts, labeled by genre
- `confusion_matrix.csv`: raw counts
- `metrics.txt` and `metrics.json`: accuracy, loss, macro precision/recall/F1,
  weighted F1, per-genre classification report (text) and run details
- `history.csv`, `history.json`: per-epoch metrics
- `predictions.csv`: track identifiers, true/predicted genres and correctness
- `probe_best.pt`: validation-selected probe state dictionary with metadata

Each variant's summary CSV and JSON list its completed probes. The comparisons/
summary combines both checkpoint variants for a multi-variant run.

Reload a saved classifier as follows:

```python
import torch
from src.models import GenreProbe

saved = torch.load("path/to/probe_best.pt", map_location="cpu", weights_only=True)
meta = saved["metadata"]
probe = GenreProbe(meta["input_dim"], meta["hidden_dim"],
                   meta["num_classes"], meta["dropout"])
probe.load_state_dict(saved["probe_state_dict"])
probe.eval()
# Feed pooled features built with the same MusicConRec checkpoint/preprocessing.
# meta["class_names"][logits.argmax(dim=1).item()] gives the predicted genre.
```

## Tests

```bash
python3 -m unittest discover -s tests -v
```

The tests include deterministic split checks, result generation, and a
synthetic audio/feature/probe smoke test (requires PyTorch, TorchAudio,
SoundFile and tqdm, but no remote model or real GTZAN audio). No real training
results are included in this project.
