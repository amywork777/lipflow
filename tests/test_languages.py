import json
from types import SimpleNamespace

import pytest

from lipflow import vsr
from lipflow.languages import pack_config, RawTranscript


@pytest.mark.parametrize("lang,word", [("es", "mañana"), ("zh-CN", "明天")])
def test_character_pack(tmp_path, lang, word):
    root = tmp_path / lang
    tokens = ["<blank>", "<unk>", "<space>", *dict.fromkeys(word), "<eos>"]
    for sub in ("vsr", "lm"):
        folder = root / sub
        folder.mkdir(parents=True)
        (folder / "model.pth").write_bytes(b"fixture")
        config = [9216, len(tokens), {"char_list": tokens}] if sub == "vsr" else {"backend": "pytorch"}
        (folder / "model.json").write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
    assert pack_config(tmp_path, lang)["char_list"] == tokens
    assert RawTranscript(lang)([word, "wrong"]) == word
    assert vsr.LipReader._clean(word + "<space>" + word + "<eos>") == word + " " + word
    (root / "vsr/model.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="char_list"):
        pack_config(tmp_path, lang)


def test_missing_pack_never_falls_back_to_english(tmp_path):
    with pytest.raises(FileNotFoundError, match="zh-CN"):
        pack_config(tmp_path, "zh-CN")
    with pytest.raises(ValueError):
        pack_config(tmp_path, "../en")


def test_pack_load_uses_only_its_own_weights(tmp_path, monkeypatch):
    from lipflow import paths
    for name in ("PERSONAL_LM", "PERSONAL_VSR"):
        monkeypatch.setattr(paths, name, str(tmp_path))
    monkeypatch.setattr(vsr, "MODELS", str(tmp_path))
    tokens = ["<blank>", "你", "好", "<eos>"]
    for sub in ("vsr", "lm"):
        folder = tmp_path / "zh-CN" / sub
        folder.mkdir(parents=True)
        (folder / "model.pth").write_bytes(b"fixture")
        (folder / "model.json").write_text(json.dumps({"char_list": tokens, "backend": "pytorch"}), encoding="utf-8")
    class Model(vsr.torch.nn.Module):
        def __init__(self, size, args):
            super().__init__()
            assert size == len(tokens)
            self.encoder = vsr.torch.nn.Identity()

        def scorers(self):
            return {}

    loaded = []
    monkeypatch.setattr(vsr, "E2E", Model)
    monkeypatch.setattr(vsr, "_load_weights", lambda module, path: loaded.append(str(path)))
    monkeypatch.setattr(vsr, "get_model_conf", lambda *a: SimpleNamespace(backend="pytorch"))
    monkeypatch.setattr(vsr, "dynamic_import_lm", lambda *a: Model)
    monkeypatch.setattr(vsr, "BatchBeamSearch", lambda **kwargs: vsr.torch.nn.Identity())
    reader = vsr.LipReader(device="cpu", lang="zh-CN")
    assert loaded == [str(tmp_path / "zh-CN" / sub / "model.pth") for sub in ("vsr", "lm")]
    assert reader.token_list == tokens
    assert not reader.personal_lm and not reader.personal_vsr


def test_file_cli_passes_language_and_skips_cleanup(monkeypatch, capsys):
    from lipflow import __main__, languages, offline
    monkeypatch.setattr(languages, "pack_config", lambda *args: {})
    monkeypatch.setattr(vsr, "LipReader", lambda **kwargs: kwargs["lang"])
    monkeypatch.setattr(offline, "transcribe_file", lambda path, reader, *args: {"es": "¿Cómo estás?"}[reader])
    __main__.main(["file", "test.mp4", "--lang", "es"])
    assert capsys.readouterr().out.strip() == "raw:   ¿Cómo estás?"


def test_doctor_reports_missing_pack_without_checking_english(tmp_path, monkeypatch, capsys):
    from lipflow import doctor
    monkeypatch.setattr(doctor, "MODELS", str(tmp_path))
    for name in ("_mac_checks", "_windows_checks", "_linux_checks"):
        monkeypatch.setattr(doctor, name, lambda line: None)
    with (tmp_path / "face_landmarker.task").open("wb") as f:
        f.truncate(3000001)
    assert doctor.doctor("es") == 1
    report = capsys.readouterr().out
    assert str(tmp_path / "es" / "vsr" / "model.json") in report
    assert "cleanup backend" not in report


def test_language_model_must_match_vocabulary(tmp_path):
    for sub in ("vsr", "lm"):
        folder = tmp_path / "es" / sub
        folder.mkdir(parents=True)
        (folder / "model.pth").write_bytes(b"fixture")
        config = {"char_list": ["<blank>", "a", "<eos>"]} if sub == "vsr" else {
            "backend": "pytorch", "n_vocab": 5000}
        (folder / "model.json").write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="vocabulary"):
        pack_config(tmp_path, "es")
