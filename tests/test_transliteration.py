import pytest

from goliplot.transliteration import Transliterator
from goliplot.transliteration.base import Transliterator as TransliteratorImpl


@pytest.fixture()
def latin_to_latin_table():
    """Toy alignment table: 'a'->'x', 'b'->'z' with near-equal costs."""
    return {
        ("a", "x"): 0.5,
        ("b", "z"): 0.5,
        ("ab", "w"): 0.4,
    }


class TestTransliterator:
    def test_identity_for_english(self):
        t = Transliterator(source_lang="en", target_lang="en")
        assert t.transliterate("Hello") == "Hello"  # both coders are identity

    def test_translate_string_uses_table(self, latin_to_latin_table):
        func = TransliteratorImpl._transliterate_string(latin_to_latin_table)
        assert func("ab") in {"w", "xz"}

    def test_translate_string_unknown_letters(self, latin_to_latin_table):
        func = TransliteratorImpl._transliterate_string(latin_to_latin_table)
        assert func("c") == ""  # no alignment available

    def test_lowercases_input(self, latin_to_latin_table):
        func = TransliteratorImpl._transliterate_string(latin_to_latin_table)
        assert func("AB") == func("ab")


class TestChainedTransliteration:
    """Regression: the original called decoder(word) — never on the encoder
    output — so non-English source languages produced the identity mapping."""

    def test_encoder_output_feeds_decoder(self):
        calls = []

        def fake_encoder(word):
            calls.append(("encoder", word))
            return "encoded_" + word

        def fake_decoder(word):
            calls.append(("decoder", word))
            return "decoded_" + word

        t = TransliteratorImpl.__new__(TransliteratorImpl)
        t.source_lang = "xx"
        t.target_lang = "yy"
        t.encoder = fake_encoder
        t.decoder = fake_decoder
        result = t.transliterate("hello")
        assert result == "decoded_encoded_hello"
        assert calls == [("encoder", "hello"), ("decoder", "encoded_hello")]
