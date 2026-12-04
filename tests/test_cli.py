"""End-to-end CLI tests through ``main(argv)``."""

import pytest

from goliplot.__main__ import main


class TestCLI:
    def test_detect(self, capsys, tmp_path):
        p = tmp_path / "input.txt"
        p.write_text("This is an English sentence.\n", encoding="utf-8")
        assert main(["detect", "--input", str(p)]) == 0
        out = capsys.readouterr().out
        assert "English" in out
        assert "This is an English sentence." in out

    def test_tokenize(self, capsys, tmp_path):
        p = tmp_path / "input.txt"
        p.write_text("Hello world. How are you?\n", encoding="utf-8")
        assert main(["tokenize", "--input", str(p)]) == 0
        out = capsys.readouterr().out
        assert "Hello world ." in out or "Hello world." in out
        assert "How are you ?" in out or "How are you?" in out

    def test_tokenize_only_sent(self, capsys, tmp_path):
        p = tmp_path / "input.txt"
        p.write_text("One sentence. Two sentences.\n", encoding="utf-8")
        assert main(["tokenize", "--only-sent", "--input", str(p)]) == 0
        out = capsys.readouterr().out
        assert "One sentence." in out
        assert "Two sentences." in out

    def test_cat(self, capsys, tmp_path):
        p = tmp_path / "input.txt"
        p.write_text("verbatim line\n", encoding="utf-8")
        assert main(["cat", "--input", str(p)]) == 0
        assert "verbatim line" in capsys.readouterr().out

    def test_count(self, capsys, tmp_path):
        p = tmp_path / "corpus.txt"
        p.write_text("apple banana apple\nbanana apple\n", encoding="utf-8")
        assert main(["count", "--most-freq", "2", "--input", str(p)]) == 0
        out = capsys.readouterr().out
        assert "apple\t3" in out
        assert "banana\t2" in out

    def test_count_min_count(self, capsys, tmp_path):
        p = tmp_path / "corpus.txt"
        p.write_text("apple banana apple\nbanana apple\n", encoding="utf-8")
        assert main(["count", "--min-count", "3", "--input", str(p)]) == 0
        out = capsys.readouterr().out
        assert "apple\t3" in out
        assert "banana" not in out

    def test_sentiment_zero_without_models(self, capsys, tmp_path, data_dir):
        p = tmp_path / "input.txt"
        p.write_text("Wonderful experience!\n", encoding="utf-8")
        assert main(["sentiment", "--lang", "en", "--input", str(p)]) == 0
        out = capsys.readouterr().out
        assert "Wonderful experience!" in out

    def test_morph_without_extra_raises_clean(self, tmp_path, data_dir):
        p = tmp_path / "input.txt"
        p.write_text("words\n", encoding="utf-8")
        try:
            import morfessor  # noqa: F401

            pytest.skip("morfessor installed")
        except ImportError:
            # Without the extra: either Morfessor is missing or the model is
            # not downloaded — both raise a helpful MissingModelError.
            with pytest.raises(Exception):
                main(["morph", "--lang", "en", "--input", str(p)])

    def test_lang_detection_used_when_auto(self, capsys, tmp_path):
        p = tmp_path / "input.txt"
        p.write_text("Hello there. General conversation.\n", encoding="utf-8")
        # tokenize without --lang: auto-detect path runs Detector first
        assert main(["tokenize", "--input", str(p)]) == 0

    def test_missing_subcommand_errors(self, capsys):
        with pytest.raises(SystemExit):
            main([])

    def test_unknown_subcommand_errors(self, capsys):
        with pytest.raises(SystemExit):
            main(["frobnicate"])
