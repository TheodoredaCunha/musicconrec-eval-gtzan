"""GTZAN audio: load a track, resample, and turn it into fixed windows."""
import math
import warnings

import numpy as np
import soundfile as sf
import torch
import torchaudio
from torch.utils.data import Dataset
from tqdm.auto import tqdm


def validate_audio(tracks, skip_unreadable=True):
    valid, invalid = [], []
    for track in tqdm(tracks, desc="Checking audio"):
        try:
            with sf.SoundFile(str(track.path)) as audio:
                if audio.frames <= 0 or audio.samplerate <= 0:
                    raise ValueError("Empty or invalid audio")
                # Decode the entire file to identify damaged recordings.
                decoded = 0
                for block in audio.blocks(blocksize=262144, dtype="float32", always_2d=True):
                    decoded += len(block)
                    if not np.isfinite(block).all():
                        raise ValueError("Audio contains non-finite samples")
                if decoded == 0 or decoded < audio.frames:
                    raise ValueError("Incomplete audio decoding")
            valid.append(track)
        except (OSError, RuntimeError, ValueError) as exc:
            if not skip_unreadable:
                raise RuntimeError(f"Cannot decode {track.track_id}: {exc}") from exc
            invalid.append({"track": track.track_id, "reason": str(exc)})
            warnings.warn(f"Excluding {track.track_id}: {exc}")
    return valid, invalid


def segment_audio(waveform, segment_samples):
    """Non-overlapping windows; retain a padded tail only if >= half a window."""
    if waveform.numel() == 0:
        raise ValueError("Empty waveform")
    frames = []
    for start in range(0, waveform.numel(), segment_samples):
        part = waveform[start:start + segment_samples]
        if part.numel() < segment_samples:
            if frames and part.numel() < segment_samples / 2:
                break
            part = torch.nn.functional.pad(part, (0, segment_samples - part.numel()))
        frames.append(part)
    return torch.stack(frames).unsqueeze(1)  # [windows, 1, samples]


class GTZANDataset(Dataset):
    def __init__(self, tracks, sample_rate=24000, segment_seconds=5.0,
                 max_track_seconds=30.0):
        self.tracks = list(tracks)
        self.sample_rate = int(sample_rate)
        self.segment_samples = round(self.sample_rate * float(segment_seconds))
        self.max_track_samples = round(self.sample_rate * float(max_track_seconds))
        if min(self.sample_rate, self.segment_samples, self.max_track_samples) <= 0:
            raise ValueError("Audio durations and sample rate must be positive.")
        self.resamplers = {}

    def __len__(self):
        return len(self.tracks)

    def __getitem__(self, index):
        item = self.tracks[index]
        with sf.SoundFile(str(item.path)) as file:
            original_sr = file.samplerate
            frames = min(file.frames, math.ceil(self.max_track_samples * original_sr / self.sample_rate))
            sound = file.read(frames, dtype="float32", always_2d=True)
        wave = torch.from_numpy(sound).mean(dim=1)
        if original_sr != self.sample_rate:
            if original_sr not in self.resamplers:
                self.resamplers[original_sr] = torchaudio.transforms.Resample(
                    original_sr, self.sample_rate)
            wave = self.resamplers[original_sr](wave)
        wave = wave[:self.max_track_samples]
        return {"audio": segment_audio(wave, self.segment_samples),
                "label": item.label, "track": item.track_id}


def collate_tracks(items):
    return {
        "audio": torch.cat([item["audio"] for item in items], dim=0),
        "lengths": [item["audio"].shape[0] for item in items],
        "labels": torch.tensor([item["label"] for item in items], dtype=torch.long),
        "tracks": [item["track"] for item in items],
    }
