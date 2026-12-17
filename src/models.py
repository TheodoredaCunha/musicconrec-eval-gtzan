"""Frozen MusicConRec encoder and trainable MLP probes."""
from torch import nn


class GenreProbe(nn.Module):
    def __init__(self, input_dim=128, hidden_dim=512, num_classes=10, dropout=0.2):
        super().__init__()
        self.probe = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(p=float(dropout)),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        return self.probe(x)


def make_probe(mode, config):
    dim = int(config["model"]["embedding_dim"])
    if mode == "audio":
        input_dim = dim
    elif mode == "audio_projected":
        input_dim = 2 * dim
    else:
        raise ValueError(f"Unknown probe mode: {mode}")
    params = config["probe"]
    return GenreProbe(input_dim, int(params["hidden_dim"]), int(params["num_classes"]),
                      float(params.get("dropout", 0.2)))


def load_musicconrec(config, device):
    from transformers import AutoModel

    settings = config["model"]
    variant = settings["experiment_variant"]
    if variant not in ("without_chord_beat", "with_chord_beat"):
        raise ValueError(f"Unknown model variant: {variant}")
    subfolder = settings[f"{variant}_subfolder"]
    model = AutoModel.from_pretrained(
        settings["model_id"],
        subfolder=subfolder,
        revision=settings.get("revision"),
        trust_remote_code=settings.get("trust_remote_code", True),
    ).to(device)
    model.eval()
    model.requires_grad_(False)
    revision = getattr(model.config, "_commit_hash", None) or settings.get("revision")
    return model, subfolder, revision
