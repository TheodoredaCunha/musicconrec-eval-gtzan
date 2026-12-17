"""Train track-level GTZAN genre probes with MusicConRec."""
import argparse
import copy
import csv
from datetime import datetime, timezone
import json
from pathlib import Path

import yaml


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path,
                        default=Path(__file__).resolve().parents[1] / "config.yaml")
    parser.add_argument("--probe", choices=["audio", "audio_projected", "both"])
    parser.add_argument("--variant", choices=["without_chord_beat", "with_chord_beat", "both"])
    parser.add_argument("--split", choices=["stratified", "filtered", "manifest"])
    parser.add_argument("--manifest", help="Custom track/split CSV (implies --split manifest)")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--device", help="auto, cpu, cuda, cuda:0, ...")
    parser.add_argument("--no-cache", action="store_true", help="Bypass feature cache")
    return parser.parse_args()


def select_modes(variant, selection):
    if selection not in ("audio", "audio_projected", "both"):
        raise ValueError(f"Unknown probe mode: {selection}")
    if selection == "both":
        if variant == "without_chord_beat":
            print("Using audio-only probe for reconstruction-only checkpoint.")
            return ["audio"]
        return ["audio", "audio_projected"]
    return [selection]


def prepare_run_dir(run_dir, config, partitions, invalid, omitted):
    from .splits import save_manifest

    run_dir.mkdir(parents=True, exist_ok=False)
    save_manifest(run_dir / "split_manifest.csv", partitions)
    (run_dir / "excluded_tracks.json").write_text(
        json.dumps({"unreadable": invalid, "omitted_by_partition": omitted}, indent=2),
        encoding="utf-8")
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8")


def save_summary(run_dir, rows):
    (run_dir / "summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    with (run_dir / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()
    import torch
    from torch.utils.data import DataLoader
    from .dataset import GTZANDataset, collate_tracks, validate_audio
    from .splits import GENRES, discover_tracks, partition_tracks
    from .features import extract_split, build_features
    from .models import load_musicconrec
    from .train import set_seed, train_probe

    config_path = args.config.resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if args.probe is not None:
        config["probe"]["probe_inputs"] = args.probe
    if args.variant is not None:
        config["model"]["experiment_variant"] = args.variant
    if args.split is not None:
        config["dataset"]["split_mode"] = args.split
    if args.manifest is not None:
        config["dataset"].update(split_mode="manifest", split_manifest=args.manifest)
    if args.epochs is not None:
        config["probe"]["epochs"] = args.epochs
    if args.device is not None:
        config["device"] = args.device
    if args.no_cache:
        config["results"]["cache_features"] = False

    config["probe"].update(num_classes=len(GENRES), label_offset=0)
    set_seed(int(config["seed"]))
    device_name = config.get("device", "auto")
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")
    print(f"Device: {device}")

    data = config["dataset"]
    dataset_root = (config_path.parent / data["root"]).resolve()
    results_root = (config_path.parent / config["results"]["root"]).resolve()
    selection = config["probe"]["probe_inputs"]
    chosen = config["model"]["experiment_variant"]
    variants = ["without_chord_beat", "with_chord_beat"] if chosen == "both" else [chosen]
    if any(v not in ("without_chord_beat", "with_chord_beat") for v in variants):
        raise ValueError(f"Unknown model variant: {chosen}")
    if chosen == "both" and selection == "audio_projected":
        raise ValueError("For the standard three experiments use --variant both --probe both. "
                         "A reconstruction-only model may not expose projected embeddings.")

    tracks = discover_tracks(dataset_root)
    tracks, invalid = validate_audio(tracks, bool(data.get("skip_unreadable", True)))
    partitions, omitted = partition_tracks(
        tracks, data, int(config["seed"]), config_path.parent,
        unreadable_ids=[row["track"] for row in invalid],
    )

    print("Split sizes (tracks):", {name: len(rows) for name, rows in partitions.items()})
    if data["split_mode"] == "stratified":
        print("Note: stratified track split is not an artist/fault-filtered split.")
    datasets = {name: GTZANDataset(rows, data["sample_rate"], data["segment_seconds"],
                                   data["max_track_seconds"])
                for name, rows in partitions.items()}
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    # Both variants share the same run timestamp and track partition.
    # Only a multi-variant invocation needs a cross-variant summary directory.
    comparison_dir = None
    if len(variants) > 1:
        comparison_dir = results_root / "comparisons" / run_id
        prepare_run_dir(comparison_dir, config, partitions, invalid, omitted)
    comparison = []
    completed_dirs = []
    for variant in variants:
        run_config = copy.deepcopy(config)
        run_config["model"]["experiment_variant"] = variant
        modes = select_modes(variant, selection)
        run_dir = results_root / variant / run_id
        prepare_run_dir(run_dir, run_config, partitions, invalid, omitted)
        variant_summary = []
        backbone, subfolder, revision = load_musicconrec(run_config, device)
        print(f"Model: {run_config['model']['model_id']} / {subfolder}")
        # Warn about an unexpected input sample rate if the remote config exposes it.
        expected_sr = getattr(backbone.config, "sample_rate", None)
        if expected_sr is not None and int(expected_sr) != int(data["sample_rate"]):
            raise ValueError(f"Model sample rate {expected_sr} differs from dataset.sample_rate; update config.yaml.")
        parts = {}
        for split, dataset in datasets.items():
            loader = DataLoader(dataset, batch_size=int(data["track_batch_size"]),
                                shuffle=False, num_workers=int(data["num_workers"]),
                                pin_memory=device.type == "cuda", collate_fn=collate_tracks)
            parts[split] = extract_split(
                backbone, loader, split, run_config, device, results_root / "feature_cache",
                subfolder, revision, need_projected="audio_projected" in modes,
                use_cache=bool(config["results"]["cache_features"]))
        del backbone
        if device.type == "cuda":
            torch.cuda.empty_cache()

        metadata = {
            "task": "genre",
            "class_names": list(GENRES),
            "model_id": run_config["model"]["model_id"],
            "model_subfolder": subfolder, "model_revision": revision,
            "experiment_variant": variant, "device": str(device),
            "split_mode": data["split_mode"], "run_id": run_id,
            "test_tracks": [t.track_id for t in partitions["test"]],
            "config": run_config,
        }
        for mode in modes:
            splits = {
                name: (build_features(emb, mode, run_config["model"]["normalize_embeddings"]), labels)
                for name, (emb, labels) in parts.items()
            }
            metrics = train_probe(mode, splits, run_config, device,
                                  run_dir / mode, metadata)
            row = {k: metrics[k] for k in (
                "experiment_variant", "feature_mode", "input_dim", "best_epoch",
                "best_valid_accuracy", "test_accuracy", "test_macro_f1", "test_weighted_f1", "test_loss")}
            variant_summary.append(row)
            save_summary(run_dir, variant_summary)
            comparison.append(row)
            if comparison_dir is not None:
                save_summary(comparison_dir, comparison)
        del parts
        completed_dirs.append(run_dir)

    for run_dir in completed_dirs:
        print(f"Results: {run_dir}")
    if comparison_dir is not None:
        print(f"Cross-variant comparison: {comparison_dir}")


if __name__ == "__main__":
    main()
