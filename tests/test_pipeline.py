import importlib.util
from pathlib import Path
import tempfile
import unittest

HAS_DEPS = all(importlib.util.find_spec(p) is not None
               for p in ("torch", "torchaudio", "soundfile", "tqdm"))


@unittest.skipUnless(HAS_DEPS, "Install PyTorch/audio dependencies to run synthetic pipeline test.")
class PipelineTest(unittest.TestCase):
    def test_dummy_encoder_and_both_probes(self):
        import numpy as np
        import soundfile as sf
        import torch
        import yaml
        from torch.utils.data import DataLoader
        from src.dataset import GTZANDataset, collate_tracks, validate_audio, segment_audio
        from src.splits import Track, GENRES
        from src.features import extract_split, build_features
        from src.train import train_probe

        class DummyEncoder(torch.nn.Module):
            def forward(self, audio):
                value = audio.mean(dim=2)
                return {"audio_embedding": value.repeat(1, 128),
                        "projected_embedding": (value + 0.1).repeat(1, 128)}

        config = yaml.safe_load((Path(__file__).resolve().parents[1] / "config.yaml").read_text())
        config["probe"].update(epochs=1, batch_size=5, hidden_dim=16)
        config["dataset"].update(batch_size=3)
        cpu = torch.device("cpu")
        self.assertEqual(segment_audio(torch.zeros(20), 8).shape, (3, 1, 8))
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            model = DummyEncoder()
            parts, test_tracks = {}, []
            for split in ("train", "valid", "test"):
                folder = root / split
                folder.mkdir()
                tracks = []
                for i, name in enumerate(GENRES):
                    path = folder / f"{name}.wav"
                    sf.write(path, np.full(320, 0.01 * i, dtype="float32"), 8000)
                    tracks.append(Track(path, f"{name}/{name}.wav", i))
                valid, invalid = validate_audio(tracks)
                self.assertEqual(len(valid), 10)
                self.assertEqual(invalid, [])
                dataset = GTZANDataset(tracks, sample_rate=8000, segment_seconds=0.02,
                                       max_track_seconds=0.04)
                loader = DataLoader(dataset, batch_size=3, collate_fn=collate_tracks)
                kwargs = dict(backbone=model, loader=loader, split=split, config=config, device=cpu,
                              cache_dir=root / "cache", subfolder="dummy", revision="1",
                              need_projected=True)
                parts[split] = extract_split(**kwargs)
                cached, labels = extract_split(**kwargs)
                self.assertTrue(torch.equal(cached["audio"], parts[split][0]["audio"]))
                self.assertTrue(torch.equal(labels, parts[split][1]))
                if split == "test":
                    test_tracks = [track.track_id for track in tracks]
            for mode, dim in (("audio", 128), ("audio_projected", 256)):
                splits = {split: (build_features(emb, mode), labels)
                          for split, (emb, labels) in parts.items()}
                self.assertEqual(splits["train"][0].shape, (10, dim))
                metadata = {"task": "genre", "class_names": list(GENRES),
                            "test_tracks": test_tracks}
                output = root / mode
                metrics = train_probe(mode, splits, config, cpu, output, metadata)
                self.assertEqual(metrics["input_dim"], dim)
                self.assertTrue((output / "probe_best.pt").is_file())
                self.assertEqual(len((output / "predictions.csv").read_text().splitlines()), 11)
