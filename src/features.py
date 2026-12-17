"""Extract a frozen embedding for each track by averaging its segment embeddings."""
import hashlib
import json
import os
from collections.abc import Mapping
from pathlib import Path

import torch
from torch.nn import functional as F
from tqdm.auto import tqdm


def get_embedding(outputs, key, batch_size, dim):
    value = outputs.get(key) if isinstance(outputs, Mapping) else getattr(outputs, key, None)
    if value is None:
        keys = list(outputs.keys()) if hasattr(outputs, "keys") else []
        raise KeyError(f"MusicConRec output missing {key!r}; available keys: {keys}. "
                       "Check config.yaml or choose the audio-only probe.")
    if not torch.is_tensor(value) or tuple(value.shape) != (batch_size, dim):
        raise ValueError(f"Expected {key!r} shape ({batch_size}, {dim}), "
                         f"got {getattr(value, 'shape', type(value))}.")
    return value


def mean_pool_segments(embeddings, lengths):
    if sum(lengths) != len(embeddings) or any(n <= 0 for n in lengths):
        raise ValueError("Segment counts do not match the embedding tensor.")
    return torch.stack([part.mean(dim=0) for part in embeddings.split(lengths, dim=0)])


def build_features(embeddings, mode, normalize=False):
    audio = embeddings["audio"]
    if normalize:
        audio = F.normalize(audio, p=2, dim=1)
    if mode == "audio":
        return audio
    if mode == "audio_projected":
        projected = embeddings["projected"]
        if normalize:
            projected = F.normalize(projected, p=2, dim=1)
        return torch.cat((audio, projected), dim=1)
    raise ValueError(f"Unknown probe mode: {mode}")


def extract_split(backbone, loader, split, config, device, cache_dir,
                  subfolder, revision, need_projected=False, use_cache=True):
    settings = config["model"]
    dim = int(settings["embedding_dim"])
    roles = {"audio": settings["audio_embedding_key"]}
    if need_projected:
        roles["projected"] = settings["projected_embedding_key"]

    dataset = loader.dataset
    tracks = [t.track_id for t in dataset.tracks]
    expected_labels = torch.tensor([t.label for t in dataset.tracks], dtype=torch.long)
    fingerprint = []
    for track in dataset.tracks:
        stat = track.path.stat()
        fingerprint.append([str(track.path), track.track_id, track.label,
                            stat.st_size, stat.st_mtime_ns])
    identity = {
        "schema": "gtzan-track-mean-v1",
        "model": settings["model_id"], "subfolder": subfolder, "revision": revision,
        "tracks": fingerprint, "sample_rate": dataset.sample_rate,
        "segment_samples": dataset.segment_samples, "max_track_samples": dataset.max_track_samples,
        "audio_key": settings["audio_embedding_key"],
        "projected_key": settings["projected_embedding_key"], "embedding_dim": dim,
    }
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    cache_file = Path(cache_dir) / f"{split}_{digest}.pt"
    if use_cache and cache_file.is_file():
        cached = torch.load(cache_file, map_location="cpu", weights_only=True)
        embeddings = cached["embeddings"]
        if (cached["tracks"] == tracks and torch.equal(cached["labels"], expected_labels)
                and all(k in embeddings and embeddings[k].shape == (len(dataset), dim)
                        for k in roles)):
            print(f"Using cached {split}: {cache_file.name}")
            return embeddings, cached["labels"]

    chunks = {role: [] for role in roles}
    label_batches, actual_tracks = [], []
    limit = int(config["dataset"]["batch_size"])
    if limit < 1:
        raise ValueError("dataset.batch_size must be positive.")
    backbone.eval()
    with torch.no_grad():
        for batch in tqdm(loader, desc=f"Embedding tracks [{split}]"):
            piece_embeddings = {role: [] for role in roles}
            for piece in batch["audio"].split(limit):
                audio = piece.to(device, non_blocking=True)
                outputs = backbone(audio)
                for role, key in roles.items():
                    tensor = get_embedding(outputs, key, len(audio), dim)
                    piece_embeddings[role].append(tensor.detach().to(device="cpu", dtype=torch.float32))
            for role in roles:
                chunks[role].append(mean_pool_segments(torch.cat(piece_embeddings[role]), batch["lengths"]))
            label_batches.append(batch["labels"])
            actual_tracks.extend(batch["tracks"])

    embeddings = {role: torch.cat(parts) for role, parts in chunks.items()}
    labels = torch.cat(label_batches)
    if actual_tracks != tracks or not torch.equal(labels, expected_labels):
        raise RuntimeError("Feature extraction order differs from split manifest.")
    if any(not torch.isfinite(value).all() for value in embeddings.values()):
        raise ValueError("MusicConRec returned non-finite embeddings.")
    if use_cache:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        temp = cache_file.with_suffix(f".{os.getpid()}.tmp")
        try:
            torch.save({"embeddings": embeddings, "labels": labels, "tracks": tracks}, temp)
            temp.replace(cache_file)
        finally:
            temp.unlink(missing_ok=True)
    return embeddings, labels
