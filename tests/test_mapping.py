import pickle

import numpy as np
import pytest

from goliplot.mapping import (
    CaseExpander,
    CountedVocabulary,
    DigitExpander,
    Embedding,
    OrderedVocabulary,
)


class TestCountedVocabulary:
    def test_orders_by_frequency(self):
        vocab = CountedVocabulary({"a": 1, "b": 5, "c": 3})
        assert vocab.words == ["b", "c", "a"]
        assert vocab["b"] == 0
        assert "b" in vocab and "z" not in vocab
        assert len(vocab) == 3

    def test_most_frequent(self):
        vocab = CountedVocabulary({"a": 1, "b": 5, "c": 3})
        assert vocab.most_frequent(2).words == ["b", "c"]

    def test_min_count(self):
        vocab = CountedVocabulary({"a": 1, "b": 5, "c": 3})
        assert vocab.min_count(2).words == ["b", "c"]

    def test_delitem_updates_counts(self):
        vocab = CountedVocabulary({"a": 1, "b": 5})
        del vocab["a"]
        assert vocab.words == ["b"]
        assert vocab.word_count == {"b": 5}

    def test_str_has_counts(self):
        vocab = CountedVocabulary({"a": 1})
        assert "a\t1" in str(vocab)

    def test_getstate_roundtrip(self):
        vocab = CountedVocabulary({"a": 1, "b": 5})
        words, counts = vocab.getstate()
        assert CountedVocabulary(word_count=dict(zip(words, counts, strict=True))).word_count == vocab.word_count

    def test_from_textfile(self, tmp_path):
        p = tmp_path / "corpus.txt"
        p.write_text("a b a\nc a b\n", encoding="utf-8")
        vocab = CountedVocabulary.from_textfile(str(p))
        assert vocab.word_count["a"] == 3
        assert vocab.word_count["b"] == 2
        assert vocab.words[0] == "a"

    def test_from_vocabfile(self, tmp_path):
        p = tmp_path / "counts.tsv"
        p.write_text("a 3\nb 2\n", encoding="utf-8")
        vocab = CountedVocabulary.from_vocabfile(p)
        assert vocab.word_count == {"a": 3, "b": 2}


class TestOrderedVocabulary:
    def test_preserves_order(self):
        vocab = OrderedVocabulary(["zebra", "apple", "mango"])
        assert vocab.words == ["zebra", "apple", "mango"]
        assert vocab["apple"] == 1

    def test_accepts_bytes(self):
        vocab = OrderedVocabulary([b"cafe"])
        assert vocab.words == ["cafe"]


class TestEmbedding:
    def make_embedding(self):
        vocab = OrderedVocabulary(["king", "queen", "man", "woman"])
        vectors = np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9]], dtype=np.float32)
        return Embedding(vocabulary=vocab, vectors=vectors)

    def test_shape_mismatch_raises(self):
        vocab = OrderedVocabulary(["a", "b"])
        with pytest.raises(ValueError):
            Embedding(vocabulary=vocab, vectors=np.zeros((3, 2)))

    def test_getitem_and_contains(self):
        emb = self.make_embedding()
        assert np.allclose(emb["king"], [1.0, 0.0])
        assert "king" in emb and "zebra" not in emb

    def test_nearest_neighbors(self):
        emb = self.make_embedding()
        assert emb.nearest_neighbors("king", top_k=1) == ["queen"]

    def test_distances(self):
        emb = self.make_embedding()
        distances = emb.distances("king", ["queen", "man"])
        assert distances[0] < distances[1]

    def test_normalize_words(self):
        emb = self.make_embedding()
        normalized = emb.normalize_words()
        norms = np.linalg.norm(normalized.vectors, axis=1)
        assert np.allclose(norms, 1.0)

    def test_normalize_zero_vector_is_safe(self):
        vocab = OrderedVocabulary(["zero", "one"])
        emb = Embedding(vocabulary=vocab, vectors=np.array([[0.0, 0.0], [3.0, 4.0]]))
        normalized = emb.normalize_words()
        assert not np.isnan(normalized.vectors).any()
        assert np.allclose(normalized["one"], [0.6, 0.8])

    def test_save_load_roundtrip(self, tmp_path):
        emb = self.make_embedding()
        emb.normalize_words(inplace=True)
        p = tmp_path / "emb.pkl"
        emb.save(p)
        loaded = Embedding.load(p)
        assert loaded.words == emb.words
        assert np.allclose(loaded.vectors, emb.vectors)

    def test_most_frequent(self):
        vocab = CountedVocabulary({"a": 5, "b": 1})
        emb = Embedding(vocabulary=vocab, vectors=np.ones((2, 3), dtype=np.float32))
        assert emb.most_frequent(1).words == ["a"]
        emb.most_frequent(1, inplace=True)
        assert emb.words == ["a"]

    def test_from_word2vec_text(self, tmp_path):
        p = tmp_path / "w2v.txt"
        lines = ["3 2", "cat 1.0 2.0", "dog 3.0 4.0", "bird 5.0 6.0"]
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        emb = Embedding.from_word2vec(p)
        assert emb.words == ["cat", "dog", "bird"]
        assert np.allclose(emb["dog"], [3.0, 4.0])

    def test_from_word2vec_binary(self, tmp_path):
        import struct

        p = tmp_path / "w2v.bin"
        with p.open("wb") as f:
            f.write(b"2 2\n")
            f.write(b"cat ")
            f.write(struct.pack("<2f", 1.0, 2.0))
            f.write(b"\n")
            f.write(b"dog ")
            f.write(struct.pack("<2f", 3.0, 4.0))
            f.write(b"\n")
        emb = Embedding.from_word2vec(p, binary=True)
        assert emb.words == ["cat", "dog"]
        assert np.allclose(emb["dog"], [3.0, 4.0])

    def test_legacy_pickle_latin1(self, tmp_path):
        # Simulate an original-package pickle: protocol 2, str keys.
        state = (["café"], np.ones((1, 2), dtype=np.float32))
        p = tmp_path / "legacy.pkl"
        p.write_bytes(pickle.dumps(state, protocol=2))
        emb = Embedding.load(p)
        assert emb.words == ["café"]


class TestExpanders:
    def test_case_expander_answers_variants(self):
        vocab = OrderedVocabulary(["King", "QUEEN"])
        exp = CaseExpander(vocab)
        assert "king" in exp
        assert "queens" not in exp
        assert exp["king"] == vocab["King"]  # most_frequent strategy
        assert len(exp) >= len(vocab)

    def test_average_strategy_returns_tuple(self):
        vocab = OrderedVocabulary(["King", "KING"])
        exp = CaseExpander(vocab, strategy="average")
        ids = exp["king"]  # derived form of both originals
        assert isinstance(ids, tuple)

    def test_digit_expander(self):
        vocab = OrderedVocabulary(["####"])
        exp = DigitExpander(vocab)
        assert "1963" in exp
        assert exp["1963"] == vocab["####"]

    def test_invalid_strategy_raises(self):
        vocab = OrderedVocabulary(["a"])
        with pytest.raises(ValueError):
            CaseExpander(vocab, strategy="bogus")

    def test_embedding_apply_expansion(self):
        vocab = OrderedVocabulary(["King"])
        emb = Embedding(vocabulary=vocab, vectors=np.ones((1, 2), dtype=np.float32))
        emb.apply_expansion(CaseExpander)
        assert "king" in emb
