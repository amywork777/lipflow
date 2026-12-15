"""Read-only, manually installed visual speech packs for the Python app."""
from __future__ import annotations

import json
from pathlib import Path

LANGUAGES = ("en", "es", "zh-CN")


def pack_config(models: str | Path, lang: str) -> dict:
    if lang not in LANGUAGES or lang == "en":
        raise ValueError(f"Unknown character pack: {lang}")
    root = Path(models) / lang
    for component in ("vsr", "lm"):
        for filename in ("model.json", "model.pth"):
            path = root / component / filename
            if not path.is_file() or not path.stat().st_size:
                raise FileNotFoundError(f"Missing {path}. See README, Experimental language packs.")
    with (root / "vsr/model.json").open(encoding="utf-8") as f:
        config = json.load(f)
    if isinstance(config, list) and len(config) == 3:
        config = config[2]
    tokens = config.get("char_list") if isinstance(config, dict) else None
    if (not isinstance(tokens, list) or len(tokens) < 3 or tokens[0] != "<blank>"
            or tokens[-1] != "<eos>" or not all(isinstance(t, str) for t in tokens)):
        raise ValueError(f"{root}/vsr/model.json needs a char_list from <blank> to <eos>")
    with (root / "lm/model.json").open(encoding="utf-8") as f:
        lm = json.load(f)
    if not isinstance(lm, dict) or lm.get("backend") != "pytorch":
        raise ValueError(f"{root}/lm/model.json needs a PyTorch language model")
    if lm.get("n_vocab", len(tokens)) != len(tokens):
        raise ValueError(f"{lang} language model vocabulary does not match the visual model")
    return config


class RawTranscript:
    """Keep English cleanup, custom words and remote backends out of character packs."""

    def __init__(self, lang: str):
        self.lang = lang

    def describe(self):
        return f"off ({self.lang})"

    def __call__(self, candidates, **kwargs):
        return candidates[0]
