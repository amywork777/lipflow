"""Language packs: no model weights or torch needed."""
import json
import os

import pytest

from lipflow import langpack


def _make(tmp_path, code, conf=None, manifest=None, lm=True):
    d = tmp_path / code
    (d / "vsr").mkdir(parents=True)
    (d / "vsr" / "model.pth").write_bytes(b"x")
    (d / "vsr" / "model.json").write_text(json.dumps(conf if conf is not None else {}), encoding="utf-8")
    if lm:
        (d / "lm").mkdir()
        (d / "lm" / "model.pth").write_bytes(b"x")
        (d / "lm" / "model.json").write_text("{}", encoding="utf-8")
    if manifest is not None:
        (d / "lang.json").write_text(json.dumps(manifest), encoding="utf-8")
    return d


def test_english_default_uses_the_original_layout(tmp_path):
    pack = langpack.load("en", models_dir=str(tmp_path))
    assert pack.is_english and pack.personal
    assert pack.vsr_weights == str(tmp_path / "vsr" / "model.pth")
    assert pack.lm_weights == str(tmp_path / "lm" / "model.pth")


def test_english_tokens_are_exactly_what_vsr_py_built_before_language_packs():
    units = os.path.join(os.path.dirname(langpack.__file__), "unigram5000_units.txt")
    before = ["<blank>"] + [l.split()[0] for l in open(units, encoding="utf-8").read().splitlines()] + ["<eos>"]
    assert langpack.load("en").token_list({}) == before
    assert before[0] == "<blank>" and before[-1] == "<eos>"


def test_language_code_from_env_and_normalising(monkeypatch):
    monkeypatch.setenv("LIPFLOW_LANG", " ES ")
    assert langpack.normalize(None) == "es"
    assert langpack.normalize("pt_BR") == "pt-br"
    monkeypatch.delenv("LIPFLOW_LANG")
    assert langpack.normalize(None) == "en"


@pytest.mark.parametrize("bad", ["../etc", "es/../en", "", "e", "toolongcode", "es;rm"])
def test_codes_that_could_be_paths_are_refused(bad, monkeypatch):
    monkeypatch.delenv("LIPFLOW_LANG", raising=False)
    if bad == "":
        assert langpack.normalize(bad) == "en"  # empty falls back to the default
    else:
        with pytest.raises(langpack.LanguagePackError):
            langpack.normalize(bad)


def test_spanish_char_pack(tmp_path):
    chars = ["<blank>", "<space>", "A", "B", "Ñ", "<eos>"]
    _make(tmp_path, "es", conf={"char_list": chars},
          manifest={"name": "Spanish", "decode": {"lm_weight": 0.4}})
    pack = langpack.load("es", models_dir=str(tmp_path))
    assert pack.name == "Spanish" and not pack.is_english
    assert pack.personal is False  # the personal models are English-only
    assert pack.decode["lm_weight"] == 0.4
    assert pack.token_list({"char_list": chars}) == chars
    assert pack.vsr_weights == str(tmp_path / "es" / "vsr" / "model.pth")
    assert pack.missing_files() == []


def test_char_pack_without_char_list_says_what_to_do(tmp_path):
    _make(tmp_path, "es", conf={})
    pack = langpack.load("es", models_dir=str(tmp_path))
    with pytest.raises(langpack.LanguagePackError, match="char_list"):
        pack.token_list({})


def test_subword_pack_reads_a_units_file(tmp_path):
    d = _make(tmp_path, "pt", manifest={"tokens": "units.txt", "personal": False})
    (d / "units.txt").write_text("▁A 1\n▁B 2\n", encoding="utf-8")
    pack = langpack.load("pt", models_dir=str(tmp_path))
    assert pack.token_list({}) == ["<blank>", "▁A", "▁B", "<eos>"]


def test_missing_pack_and_missing_files(tmp_path):
    with pytest.raises(langpack.LanguagePackError, match="No language pack for 'fr'"):
        langpack.load("fr", models_dir=str(tmp_path))
    d = _make(tmp_path, "es", conf={"char_list": ["a"]})
    os.remove(d / "lm" / "model.pth")
    missing = langpack.load("es", models_dir=str(tmp_path)).missing_files()
    assert [os.path.basename(m) for m in missing] == ["model.pth"]


def test_a_pack_without_lm_folder_is_fine(tmp_path):
    _make(tmp_path, "es", conf={"char_list": ["a"]}, lm=False)
    assert langpack.load("es", models_dir=str(tmp_path)).missing_files() == []


def test_available_lists_folders_with_a_visual_model(tmp_path):
    _make(tmp_path, "es", conf={})
    (tmp_path / "junk").mkdir()
    (tmp_path / "fr").mkdir()  # no vsr/ inside: not a pack
    assert langpack.available(models_dir=str(tmp_path)) == ["en", "es"]


def test_english_still_requires_its_language_model(tmp_path):
    (tmp_path / "vsr").mkdir()
    (tmp_path / "vsr" / "model.pth").write_bytes(b"x")
    (tmp_path / "vsr" / "model.json").write_text("{}", encoding="utf-8")
    missing = langpack.load("en", models_dir=str(tmp_path)).missing_files()
    assert [os.path.basename(m) for m in missing] == ["model.pth", "model.json"]


def test_wrapped_and_bare_checkpoints_both_load():
    sd = {"embed.weight": 1, "decoder.bias": 2}
    assert langpack.unwrap_checkpoint(sd) is sd                       # bare: unchanged
    assert langpack.unwrap_checkpoint({"model": sd, "args": 3}) is sd  # ESPnet-style wrapper
    assert langpack.unwrap_checkpoint({"model": 5}) == {"model": 5}    # a weight named "model" is left alone


def test_missing_pack_error_says_where_files_go_and_where_to_get_them(tmp_path):
    with pytest.raises(langpack.LanguagePackError) as e:
        langpack.load("es", models_dir=str(tmp_path))
    msg = str(e.value)
    assert str(tmp_path / "es") in msg
    assert "Visual_Speech_Recognition_for_Multiple_Languages" in msg


def test_weights_help_for_other_languages_points_at_the_readme():
    assert "README" in langpack.weights_help("xx", "models/xx")
