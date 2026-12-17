"""Track discovery and reproducible track-level partitions."""
import csv
from dataclasses import dataclass
from pathlib import Path

from sklearn.model_selection import train_test_split

GENRES = ("blues", "classical", "country", "disco", "hiphop", "jazz", "metal", "pop", "reggae", "rock")
SPLITS = ("train", "valid", "test")
EXTENSIONS = {".wav", ".au", ".flac", ".ogg", ".mp3"}


@dataclass(frozen=True)
class Track:
    path: Path
    track_id: str
    label: int


def find_genre_root(root):
    root = Path(root).resolve()
    for candidate in (root, root / "genres", root / "genres_original",
                      root / "Data" / "genres_original", root / "GTZAN" / "genres",
                      root / "GTZAN" / "genres_original"):
        if all((candidate / genre).is_dir() for genre in GENRES):
            return candidate
    raise FileNotFoundError(
        f"No complete GTZAN genre folder layout under {root}. "
        "See dataset/README.md or set dataset.root in config.yaml."
    )


def discover_tracks(root):
    root = find_genre_root(root)
    tracks = []
    for label, genre in enumerate(GENRES):
        files = sorted(p for p in (root / genre).iterdir()
                       if p.is_file() and p.suffix.lower() in EXTENSIONS)
        if not files:
            raise ValueError(f"No audio tracks in {root / genre}")
        tracks.extend(Track(path.resolve(), f"{genre}/{path.name}", label) for path in files)
    # Do not silently include two entries for the same on-disk file.
    if len({t.path for t in tracks}) != len(tracks):
        raise ValueError("Multiple entries resolve to the same audio file.")
    return tracks


def _resolve_ids(raw_id, by_id):
    raw_id = raw_id.strip().replace("\\", "/")
    if raw_id.startswith("./"):
        raw_id = raw_id[2:]
    if raw_id in by_id:
        return raw_id
    # Published WAV paths can also be matched to alternative extensions.
    p = Path(raw_id)
    matches = [tid for tid in by_id if Path(tid).stem == p.stem and
               (p.parent == Path(".") or Path(tid).parent == p.parent)]
    if len(matches) != 1:
        raise ValueError(f"Missing or ambiguous track in split specification: {raw_id}")
    return matches[0]


def partition_tracks(tracks, settings, seed, config_dir, unreadable_ids=()):
    by_id = {track.track_id: track for track in tracks}
    mode = settings.get("split_mode", "stratified")
    unreadable_ids = set(unreadable_ids)
    excluded = []
    if mode == "stratified":
        train, valid, test = (float(settings[k]) for k in
                             ("train_fraction", "valid_fraction", "test_fraction"))
        if min(train, valid, test) <= 0 or abs(train + valid + test - 1) > 1e-8:
            raise ValueError("Split fractions must be positive and sum to 1.")
        train_set, remain = train_test_split(
            tracks, train_size=train, random_state=seed,
            stratify=[t.label for t in tracks],
        )
        valid_set, test_set = train_test_split(
            remain, train_size=valid / (valid + test), random_state=seed,
            stratify=[t.label for t in remain],
        )
        partitions = dict(train=train_set, valid=valid_set, test=test_set)
    elif mode in ("filtered", "manifest"):
        entries = []
        if mode == "filtered":
            folder = (Path(config_dir) / settings["filtered_dir"]).resolve()
            for split in SPLITS:
                path = folder / f"{split}_filtered.txt"
                if not path.is_file():
                    raise FileNotFoundError(f"Missing filtered partition: {path}")
                entries.extend((line.strip(), split)
                               for line in path.read_text(encoding="utf-8-sig").splitlines()
                               if line.strip() and not line.lstrip().startswith("#"))
        else:
            if not settings.get("split_manifest"):
                raise ValueError("Set dataset.split_manifest to a track/split CSV.")
            path = (Path(config_dir) / settings["split_manifest"]).resolve()
            with path.open(encoding="utf-8-sig", newline="") as f:
                entries.extend((row["track"], row["split"]) for row in csv.DictReader(f))
        seen = set()
        partitions = {split: [] for split in SPLITS}
        for raw_id, split in entries:
            split = split.strip().lower()
            if split == "exclude":
                continue
            if split not in SPLITS:
                raise ValueError(f"Invalid split: {split}")
            cleaned = raw_id.strip().replace("\\", "/").removeprefix("./")
            if cleaned in unreadable_ids:
                continue
            track_id = _resolve_ids(cleaned, by_id)
            if track_id in seen:
                raise ValueError(f"Track appears multiple times in partition: {track_id}")
            seen.add(track_id)
            partitions[split].append(by_id[track_id])
        excluded = sorted(set(by_id) - seen)
    else:
        raise ValueError(f"Unknown split_mode: {mode}")

    for split, rows in partitions.items():
        if not rows:
            raise ValueError(f"Empty {split} split.")
        partitions[split] = sorted(rows, key=lambda t: t.track_id)
    if set(t.label for t in partitions["train"]) != set(range(len(GENRES))):
        raise ValueError("The training split must contain all ten genres.")
    all_ids = [t.track_id for split in SPLITS for t in partitions[split]]
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("Track leakage between splits.")
    return partitions, excluded


def save_manifest(path, partitions):
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["track", "split", "genre"])
        for split in SPLITS:
            for track in partitions[split]:
                writer.writerow([track.track_id, split, GENRES[track.label]])
