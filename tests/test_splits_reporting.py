import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from src.splits import GENRES, discover_tracks, partition_tracks, save_manifest
from src.reporting import save_results
from src.main import select_modes


class SplitTest(unittest.TestCase):
    def test_track_splits_and_replay(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            genre_root = root / "Data" / "genres_original"
            for genre in GENRES:
                folder = genre_root / genre
                folder.mkdir(parents=True)
                for i in range(20):
                    (folder / f"{genre}.{i:05}.wav").touch()
            tracks = discover_tracks(root)
            self.assertEqual(len(tracks), 200)
            settings = dict(split_mode="stratified", train_fraction=0.7,
                            valid_fraction=0.15, test_fraction=0.15)
            parts, omitted = partition_tracks(tracks, settings, 42, root)
            repeated, _ = partition_tracks(tracks, settings, 42, root)
            self.assertEqual(parts, repeated)
            self.assertEqual([len(parts[s]) for s in ("train", "valid", "test")], [140, 30, 30])
            self.assertEqual(len(set(t.track_id for rows in parts.values() for t in rows)), 200)
            self.assertEqual(omitted, [])
            save_manifest(root / "manifest.csv", parts)
            replay, _ = partition_tracks(tracks, dict(split_mode="manifest", split_manifest="manifest.csv"),
                                         1, root)
            self.assertEqual(parts, replay)
            filtered = root / "filtered"
            filtered.mkdir()
            for split, rows in parts.items():
                (filtered / f"{split}_filtered.txt").write_text("\n".join(t.track_id for t in rows))
            replay, _ = partition_tracks(tracks, dict(split_mode="filtered", filtered_dir="filtered"), 0, root)
            self.assertEqual(parts, replay)
            self.assertEqual(select_modes("without_chord_beat", "both"), ["audio"])
            self.assertEqual(select_modes("with_chord_beat", "both"), ["audio", "audio_projected"])


class ReportingTest(unittest.TestCase):
    def test_genre_report(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            history = [dict(epoch=1, train_loss=1.1, train_accuracy=0.6,
                            valid_loss=1.2, valid_accuracy=0.5)]
            true = np.arange(10)
            pred = true.copy()
            pred[0] = 1
            test = dict(labels=true, predictions=pred, loss=0.8, accuracy=0.9)
            metadata = dict(task="genre", class_names=list(GENRES), feature_mode="audio",
                            input_dim=128, best_epoch=1, best_valid_accuracy=0.5)
            metrics = save_results(root, history, test, metadata, 0, 10)
            self.assertEqual(metrics["test_accuracy"], 0.9)
            self.assertEqual(metrics["macro_average_scope"], "all configured genres")
            self.assertEqual(len((root / "confusion_matrix.csv").read_text().splitlines()), 11)
            self.assertIn("blues,classical,country", (root / "confusion_matrix.csv").read_text())
            self.assertIn("Test accuracy: 90.00%", (root / "metrics.txt").read_text())
            for filename in ("training_curves.png", "confusion_matrix.png", "metrics.json", "history.json"):
                self.assertGreater((root / filename).stat().st_size, 0)
