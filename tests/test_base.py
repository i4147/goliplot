from io import StringIO

import pytest

from goliplot.base import Sequence, TextFile, TextFiles, TokenSequence


class TestSequence:
    def test_requires_str(self):
        with pytest.raises(TypeError):
            Sequence(b"bytes are not allowed")

    def test_rejects_empty(self):
        with pytest.raises(ValueError):
            Sequence("")

    def test_default_boundaries(self):
        s = Sequence("hello world")
        assert s.idx == [0, 11]
        assert list(s) == ["hello world"]
        assert s.tokens() == ["hello world"]

    def test_iter_and_tokens(self):
        s = Sequence("One. Two.")
        s.idx = [0, 4, 9]
        assert list(s) == ["One.", " Two."]  # raw slices keep whitespace
        assert s.tokens() == ["One.", "Two."]  # tokens() strips

    def test_empty_segments_are_skipped(self):
        # Segment [4:5] is a bare space: tokens() strips it away.
        # (Punctuation-only segments like "." are kept — strip() only
        # removes whitespace, matching the original semantics.)
        s = Sequence("One. Two.")
        s.idx = [0, 4, 5, 9]
        assert s.tokens() == ["One.", "Two."]

    def test_str(self):
        s = Sequence("A\nB")
        s.idx = [0, 2, 3]
        assert str(s) == "A\nB"

    def test_split_by_other_sequence(self):
        text = "Hello world. How are you?"
        words = Sequence(text)
        words.idx = [0, 5, 6, 12, 13, 16, 17, 20, 21, 24, 25]
        sents = Sequence(text)
        sents.idx = [0, 12, 25]
        chunks = list(words.split(sents))
        assert [c.text for c in chunks] == ["Hello world.", " How are you?"]
        assert chunks[0].tokens() == ["Hello", "world."]
        assert chunks[1].tokens() == ["How", "are", "you", "?"]

    def test_equality(self):
        assert Sequence("abc") == Sequence("abc")
        assert Sequence("abc") != Sequence("abd")


class TestTokenSequence:
    def test_sliding_window(self):
        ts = TokenSequence(["a", "b", "c"])
        assert list(ts.sliding_window(2)) == [("a", "b"), ("b", "c")]

    def test_sliding_window_padding(self):
        ts = TokenSequence(["a", "b"])
        windows = list(ts.sliding_window(2, padding="<p>"))
        assert windows[0] == ("<p>", "a")
        assert windows[-1] == ("b", "<p>")


class TestTextFile:
    def test_read_and_peek(self, tmp_path):
        p = tmp_path / "sample.txt"
        p.write_text("Hello goliplot.\nSecond line.\n", encoding="utf-8")
        tf = TextFile(p)
        assert tf.peek(5) == "Hello"
        assert tf.read(5) == "Hello"  # served from the peek buffer
        assert tf.read() == " goliplot.\nSecond line.\n"
        tf.close()

    def test_iter_delimiter(self, tmp_path):
        p = tmp_path / "records.txt"
        p.write_text("alpha|beta|gamma", encoding="utf-8")
        tf = TextFile(p, delimiter="|")
        assert list(tf) == ["alpha|", "beta|", "gamma"]
        tf.close()

    def test_iter_chunks(self, tmp_path):
        p = tmp_path / "lines.txt"
        p.write_text("\n".join(str(i) for i in range(7)) + "\n", encoding="utf-8")
        tf = TextFile(p)
        chunks = list(tf.iter_chunks(3))
        assert [len(c) for c in chunks] == [3, 3, 1]
        tf.close()

    def test_apply_workers_one(self, tmp_path):
        p = tmp_path / "lines.txt"
        p.write_text("one\ntwo\n", encoding="utf-8")
        tf = TextFile(p)
        results = list(tf.apply(lambda lines: [line.strip().upper() for line in lines]))
        assert results == [["ONE", "TWO"]]
        tf.close()

    def test_accepts_int_fd(self):
        import sys

        try:
            fd = sys.stdin.fileno()
        except Exception:  # pytest replaces stdin with a pseudo-file
            import pytest

            pytest.skip("stdin is redirected")
        tf = TextFile(fd)
        assert tf.name.isdigit()
        tf.close()


class TestTextFiles:
    def test_string_inputs_are_wrapped(self, tmp_path):
        a = tmp_path / "a.txt"
        b = tmp_path / "b.txt"
        a.write_text("AAA\n", encoding="utf-8")
        b.write_text("BBB\n", encoding="utf-8")
        tfs = TextFiles([str(a), str(b)])
        assert tfs.names == [str(a), str(b)]
        assert "AAA" in tfs.read()
        assert "BBB" in tfs.read()

    def test_peek_reads_first_file(self, tmp_path):
        a = tmp_path / "a.txt"
        b = tmp_path / "b.txt"
        a.write_text("first", encoding="utf-8")
        b.write_text("second", encoding="utf-8")
        tfs = TextFiles([a, b])
        assert tfs.peek(3) == "fir"
        assert tfs.read() == "first"  # buffered peek + rest of file a
        assert tfs.read() == "second"  # a exhausted -> advance to b
        tfs.close()

    def test_rejects_empty(self):
        with pytest.raises(ValueError):
            TextFiles([])
