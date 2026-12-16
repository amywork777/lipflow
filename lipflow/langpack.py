"""Language packs: which visual model, tokens and language model Lipflow loads.

A language lives in ``models/<lang>/`` (``es``, ``pt``, ...)::

    models/es/
        lang.json          optional, see below
        vsr/model.pth      visual (lip-reading) model
        vsr/model.json     its config; for character models it also holds ``char_list``
        lm/model.pth       language model (optional)
        lm/model.json

English is the default and keeps working from the original ``models/vsr`` and ``models/lm``
folders, so existing installs need no changes.

``lang.json`` (all keys optional)::

    {
      "name": "Spanish",                # shown to the cleanup model
      "tokens": "char_list",            # "char_list": read from vsr/model.json, "unigram5000": the
                                        # bundled English subword list, or a path to a units file
      "decode": {"lm_weight": 0.4, "ctc_weight": 0.1},
      "personal": false                 # your-face / your-phrasing models are English-only for now
    }

Pick a language with ``--lang es`` or the LIPFLOW_LANG environment variable.
This module imports nothing heavy (no torch) so it can be tested and used anywhere.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODELS = os.path.join(ROOT, "models")
ENGLISH_UNITS = os.path.join(os.path.dirname(__file__), "unigram5000_units.txt")
DEFAULT_LANG = "en"

# Where to get weights for a language. They are research-only, so Lipflow doesn't host or bundle them:
# you download them yourself and drop them into models/<lang>/ (see the README, "Other languages").
MODEL_ZOO = "https://github.com/mpc001/Visual_Speech_Recognition_for_Multiple_Languages#model-zoo"
WEIGHTS_FROM = {"es": f"Spanish visual-only model and Spanish language model from the CMU-MOSEAS rows of {MODEL_ZOO}"}


def weights_help(code: str, root: str) -> str:
    """One line telling someone where the files for this language go and where to get them."""
    src = WEIGHTS_FROM.get(code)
    where = f"put vsr/model.pth, vsr/model.json (and optionally lm/model.pth, lm/model.json) in {root}"
    return f"{where}. Get them: {src}" if src else f"{where}. See the README, 'Other languages'"
_CODE = re.compile(r"^[a-z]{2,3}(-[a-z0-9]{2,8})?$")  # "es", "pt-br": never a path


class LanguagePackError(RuntimeError):
    pass


def normalize(lang: "str | None") -> str:
    """'ES', ' es ' -> 'es'. None/'' -> LIPFLOW_LANG, then English."""
    lang = (lang or os.environ.get("LIPFLOW_LANG") or DEFAULT_LANG).strip().lower().replace("_", "-")
    if not _CODE.match(lang):
        raise LanguagePackError(f"'{lang}' is not a language code like 'en' or 'es'")
    return lang


@dataclass
class LangPack:
    code: str
    name: str
    root: str  # folder holding vsr/ and lm/
    tokens: str = "char_list"  # "char_list" | "unigram5000" | path to a units file
    decode: dict = field(default_factory=dict)  # defaults for lm_weight / ctc_weight
    personal: bool = True  # may load the personal (your face / phrasing) models

    @property
    def is_english(self) -> bool:
        return self.code == DEFAULT_LANG

    @property
    def vsr_weights(self) -> str:
        return os.path.join(self.root, "vsr", "model.pth")

    @property
    def vsr_conf(self) -> str:
        return os.path.join(self.root, "vsr", "model.json")

    @property
    def lm_weights(self) -> str:
        return os.path.join(self.root, "lm", "model.pth")

    @property
    def lm_conf(self) -> str:
        return os.path.join(self.root, "lm", "model.json")

    def token_list(self, vsr_args: dict) -> "list[str]":
        """Tokens in the order the visual model was trained on, including <blank> first and <eos> last."""
        if self.tokens == "char_list":
            chars = vsr_args.get("char_list")
            if not chars:
                raise LanguagePackError(
                    f"{self.vsr_conf} has no 'char_list'. Set \"tokens\": \"unigram5000\" (or a units file) "
                    f"in {os.path.join(self.root, 'lang.json')} if this model uses subwords.")
            return list(chars)
        units_file = ENGLISH_UNITS if self.tokens == "unigram5000" else \
            (self.tokens if os.path.isabs(self.tokens) else os.path.join(self.root, self.tokens))
        with open(units_file, encoding="utf-8") as f:
            units = [line.split()[0] for line in f.read().splitlines() if line.strip()]
        return ["<blank>"] + units + ["<eos>"]

    def missing_files(self) -> "list[str]":
        """Required files that are absent. English always needs its language model; another language
        may ship without one (leave out the lm/ folder)."""
        need = [self.vsr_weights, self.vsr_conf]
        if self.is_english or os.path.isdir(os.path.join(self.root, "lm")):
            need += [self.lm_weights, self.lm_conf]
        return [p for p in need if not os.path.exists(p)]


def load(lang: "str | None" = None, models_dir: "str | None" = None) -> LangPack:
    code = normalize(lang)
    models_dir = models_dir or MODELS
    folder = os.path.join(models_dir, code)
    manifest = {}
    if os.path.exists(os.path.join(folder, "lang.json")):
        with open(os.path.join(folder, "lang.json"), encoding="utf-8") as f:
            manifest = json.load(f)

    if code == DEFAULT_LANG and not os.path.isdir(os.path.join(folder, "vsr")):
        # the original layout: models/vsr and models/lm
        return LangPack(code, manifest.get("name", "English"), models_dir,
                        tokens=manifest.get("tokens", "unigram5000"),
                        decode=manifest.get("decode", {}), personal=manifest.get("personal", True))

    if not os.path.isdir(folder):
        raise LanguagePackError(
            f"No language pack for '{code}': expected the folder {folder}\n"
            f"{weights_help(code, folder)}\nOr run with --lang en.")
    return LangPack(code, manifest.get("name", code), folder,
                    tokens=manifest.get("tokens", "unigram5000" if code == DEFAULT_LANG else "char_list"),
                    decode=manifest.get("decode", {}),
                    personal=manifest.get("personal", code == DEFAULT_LANG))


def available(models_dir: "str | None" = None) -> "list[str]":
    """Language codes with a folder under models/ (English is always there)."""
    models_dir = models_dir or MODELS
    found = {DEFAULT_LANG}
    if os.path.isdir(models_dir):
        for d in os.listdir(models_dir):
            if _CODE.match(d) and os.path.isdir(os.path.join(models_dir, d, "vsr")):
                found.add(d)
    return sorted(found)


def unwrap_checkpoint(obj):
    """A state dict, whether saved bare (the English models) or wrapped as {"model": state_dict}
    (how ESPnet's own torch_load reads older language-model checkpoints, e.g. CMU-MOSEAS)."""
    if isinstance(obj, dict) and isinstance(obj.get("model"), dict):
        return obj["model"]
    return obj
