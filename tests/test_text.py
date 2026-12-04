import pytest

from goliplot.text import BaseBlob, Chunk, Sentence, Text, Word, WordList

ENGLISH = "Beautiful is better than ugly. Explicit is better than implicit."


class TestBaseBlob:
    def test_is_str(self):
        blob = BaseBlob("hello")
        assert isinstance(blob, str)
        assert blob == "hello"
        assert blob.upper() == BaseBlob("HELLO")
        assert len(blob) == 5

    def test_rejects_non_string(self):
        with pytest.raises(TypeError):
            BaseBlob(123)  # type: ignore[arg-type]

    def test_bytes_decoded(self):
        blob = BaseBlob(b"caf\xc3\xa9")
        assert blob == "café"

    def test_language_detection(self):
        blob = Text("This is an English sentence about the weather.")
        assert blob.language.name == "English"

    def test_language_setter(self):
        blob = Text("something")
        blob.language = "fr"
        assert blob.language.code == "fr"
        assert blob.detect_language() == "fr"

    def test_add(self):
        blob = Text("hello ") + "world"
        assert isinstance(blob, Text) and blob == "hello world"
        blob2 = Text("hello ") + Text("world")
        assert blob2 == "hello world"
        with pytest.raises(TypeError):
            Text("a") + 3  # type: ignore[operator]

    def test_string_methods_return_blobs(self):
        blob = Text("Hello World")
        assert isinstance(blob.lower(), Text)
        assert isinstance(blob.replace("World", "There"), Text)
        assert isinstance(blob[:5], Text)


class TestText:
    def test_words(self):
        blob = Text(ENGLISH)
        assert blob.words[:3] == ["Beautiful", "is", "better"]

    def test_word_counts(self):
        # The original crashed: defaultdict was never imported.
        blob = Text(ENGLISH)
        counts = blob.word_counts
        assert counts["better"] == 2
        assert counts["is"] == 2

    def test_ngrams(self):
        blob = Text("one two three four")
        grams = blob.ngrams(2)
        assert [list(g) for g in grams] == [
            ["one", "two"],
            ["two", "three"],
            ["three", "four"],
        ]
        assert blob.ngrams(0) == []

    def test_sentences(self):
        blob = Text(ENGLISH)
        sentences = blob.sentences
        assert len(sentences) == 2
        assert isinstance(sentences[0], Sentence)
        assert blob.raw_sentences == [
            "Beautiful is better than ugly.",
            "Explicit is better than implicit.",
        ]

    def test_json_serialization(self):
        # The original referenced json without importing it.
        blob = Text("Nice work. Well done!")
        import json

        data = json.loads(blob.json)
        assert len(data) == 2
        assert data[0]["raw"] == "Nice work."

    def test_long_text_str_truncated(self):
        blob = Text("a" * 2000)
        assert "..." in str(blob)

    def test_split(self):
        blob = Text("a,b,c")
        assert blob.split(",") == ["a", "b", "c"]
        assert isinstance(blob.split(","), WordList)


class TestSentence:
    def test_dict_fields_exist(self):
        # The original read non-existent start_index/end_index attributes.
        sentence = Sentence("Fine day.", start_index=2, end_index=10)
        data = sentence.dict
        assert data["start_index"] == 2
        assert data["end_index"] == 10
        assert data["raw"] == "Fine day."


class TestWord:
    def test_language_override(self):
        word = Word("bonjour", language="fr")
        assert word.language == "fr"
        assert word.detect_language() == "fr"

    def test_str_behavior(self):
        word = Word("apple")
        assert isinstance(word, str)
        assert word.upper() == "APPLE"

    def test_polarity_defaults_to_zero_without_models(self, data_dir):
        word = Word("nice", language="en")
        assert word.polarity == 0.0


class TestWordList:
    def test_construction_wraps_words(self):
        wl = WordList(["a", "b"], language="en")
        assert all(isinstance(w, Word) for w in wl)
        assert wl[0] == "a"

    def test_slice_returns_wordlist(self):
        wl = WordList(["a", "b", "c"])
        sliced = wl[:2]
        assert isinstance(sliced, WordList)
        assert [str(w) for w in sliced] == ["a", "b"]

    def test_append_extend(self):
        wl = WordList(["a"])
        wl.append("b")
        wl.extend(["c", Word("d")])
        assert [str(w) for w in wl] == ["a", "b", "c", "d"]
        assert all(isinstance(w, Word) for w in wl)

    def test_count_case_insensitive(self):
        wl = WordList(["Apple", "apple", "APPLE"])
        assert wl.count("apple") == 3
        assert wl.count("apple", case_sensitive=True) == 1

    def test_upper_lower(self):
        wl = WordList(["a", "b"])
        assert [str(w) for w in wl.upper()] == ["A", "B"]


class TestChunk:
    def test_end_defaults_to_length(self):
        # The original referenced an undefined `sentence` name here.
        chunk = Chunk(["one", "two", "three"], start_index=0)
        assert chunk.end == 2
        assert chunk.tag == "Chunk"

    def test_custom_tag(self):
        chunk = Chunk(["Obama"], start_index=0, end_index=1, tag="I-PER")
        assert chunk.tag == "I-PER"
        assert "I-PER" in repr(chunk)

    def test_sentiment_without_models(self, data_dir):
        blob = Text("Obama spoke. Nice speech!")
        chunks = Chunk(["Obama"], start_index=0, end_index=1, parent=blob)
        assert chunks.positive_sentiment == 0.0
        assert chunks.negative_sentiment == 0.0
