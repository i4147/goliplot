from goliplot.base import Sequence
from goliplot.tokenize import SentenceTokenizer, WordTokenizer

TEXT = "Hello world. How are you? I am fine!"


class TestSentenceTokenizer:
    def test_splits_basic_sentences(self):
        seq = SentenceTokenizer("en").transform(Sequence(TEXT))
        assert seq.tokens() == ["Hello world.", "How are you?", "I am fine!"]

    def test_abbreviation_guard(self):
        text = "Mr. Smith went to Washington. He arrived late."
        seq = SentenceTokenizer("en").transform(Sequence(text))
        tokens = seq.tokens()
        assert tokens[0] == "Mr. Smith went to Washington."
        assert len(tokens) == 2

    def test_no_split_on_lowercase_continuation(self):
        text = "See example.com for details. Then leave."
        seq = SentenceTokenizer("en").transform(Sequence(text))
        assert "See example.com for details." in seq.tokens()

    def test_decimal_numbers(self):
        text = "The value is 3.5 today. It rises."
        seq = SentenceTokenizer("en").transform(Sequence(text))
        assert len(seq.tokens()) == 2

    def test_cjk_punctuation(self):
        text = "你好。世界！很好？"
        seq = SentenceTokenizer("en").transform(Sequence(text))
        assert seq.tokens() == ["你好。", "世界！", "很好？"]

    def test_multisegment_transform(self):
        seq_in = Sequence("One. Two.")
        seq_in.idx = [0, 5, 9]
        seq = SentenceTokenizer("en").transform(seq_in)
        assert seq.tokens() == ["One.", "Two."]

    def test_tokenizer_helpers(self):
        assert SentenceTokenizer().tokenize("A b. C d.") == ["A b.", "C d."]


class TestWordTokenizer:
    def test_words_and_punctuation(self):
        seq = WordTokenizer("en").transform(Sequence(TEXT))
        assert seq.tokens() == ["Hello", "world", ".", "How", "are", "you", "?", "I", "am", "fine", "!"]

    def test_intra_word_apostrophe(self):
        seq = WordTokenizer("en").transform(Sequence("I'm fine"))
        assert "I'm" in seq.tokens()

    def test_hyphenated_words_stay_together(self):
        seq = WordTokenizer("en").transform(Sequence("well-known fact"))
        assert "well-known" in seq.tokens()

    def test_boundaries_align_with_sentence_tokenizer(self):
        words = WordTokenizer("en").transform(Sequence(TEXT))
        sents = SentenceTokenizer("en").transform(Sequence(TEXT))
        regrouped = list(words.split(sents))
        assert [s.tokens() for s in regrouped] == [
            ["Hello", "world", "."],
            ["How", "are", "you", "?"],
            ["I", "am", "fine", "!"],
        ]

    def test_cyrillic_words(self):
        seq = WordTokenizer("ru").transform(Sequence("Привет, мир!"))
        assert seq.tokens() == ["Привет", ",", "мир", "!"]
