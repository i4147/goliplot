import importlib.util

import pytest

from goliplot.detect import Detector, Language, UnknownLanguage
from goliplot.detect import profiles

ENGLISH = "This is a short English sentence used for language detection tests."
GERMAN = "Die Schnellzugverbindung wurde leider wegen Schnee verspaetet."
RUSSIAN = "Это короткое предложение на русском языке для проверки детектора."
CHINESE = "这是一个用于测试语言检测功能的中文句子。"
JAPANESE = "これは言語検出機能をテストするための日本語の文です。"
KOREAN = "이것은 언어 감지 기능을 테스트하기 위한 한국어 문장입니다."
PERSIAN = "این یک جمله آزمایشی برای تشخیص زبان است."

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("pycld2") is not None,
    reason="pycld2 installed: CLD2 backend takes over, fallback assertions don't apply",
)


class TestLanguage:
    def test_from_code_display_name(self):
        assert Language.from_code("en").name == "English"
        assert Language.from_code("de").name == "German"
        assert Language.from_code("zh").name == "Chinese"

    def test_str_format(self):
        text = str(Language.from_code("fr"))
        assert "French" in text and "fr" in text

    def test_is_dataclass(self):
        lang = Language(code="it", confidence=90.0, read_bytes=10)
        assert lang.name == "Italian"
        assert lang.confidence == 90.0


class TestFallbackDetector:
    def test_english(self):
        detector = Detector(ENGLISH)
        assert detector.language.code == "en"
        assert detector.reliable

    def test_german(self):
        assert Detector(GERMAN).language.code in {"de", "nl"}

    def test_russian(self):
        assert Detector(RUSSIAN).language.code == "ru"

    def test_chinese(self):
        assert Detector(CHINESE).language.code == "zh"

    def test_japanese(self):
        assert Detector(JAPANESE).language.code == "ja"

    def test_korean(self):
        assert Detector(KOREAN).language.code == "ko"

    def test_persian(self):
        assert Detector(PERSIAN).language.code in {"fa", "ar", "ur"}

    def test_top3(self):
        detector = Detector(ENGLISH)
        assert 1 <= len(detector.languages) <= 3

    def test_unknown_language_raises(self):
        with pytest.raises(UnknownLanguage):
            Detector("1234567890 !@# $%^ &*()")

    def test_quiet_suppresses_exception(self):
        detector = Detector("1234567890 !@# $%^ &*()", quiet=True)
        assert detector.language.code == "unknownlanguage"
        assert not detector.reliable

    def test_supported_languages_nonempty(self):
        names = Detector.supported_languages()
        assert "English" in names

    def test_str_reports_reliability(self):
        detector = Detector(ENGLISH)
        assert "Prediction is reliable" in str(detector)


class TestProfiles:
    def test_script_counts(self):
        counts = profiles.script_counts("abc АБВ")
        assert counts["Latin"] == 3
        assert counts["Cyrillic"] == 3

    def test_rank_empty_for_noise(self):
        assert profiles.rank_languages("123 !@# ===") == []

    def test_is_reliable(self):
        assert profiles.is_reliable("some words here")
        assert not profiles.is_reliable("ab")
