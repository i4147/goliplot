"""Pure-Python language-detection profiles.

This is the fallback backend used when ``pycld2`` is not installed (it is an
optional extra). The algorithm is intentionally simple, transparent and
dependency-free:

1. Count Unicode scripts via :mod:`unicodedata` names (Kana → Japanese,
   Hangul → Korean, Han-only → Chinese, ...).
2. Within a script that hosts several languages (Latin, Cyrillic, Arabic,
   Devanagari), score candidate languages by stopword hits plus a bonus for
   language-specific diacritic letters.

It is a heuristic: it works well for typical prose and degrades gracefully —
the :class:`~goliplot.detect.Detector` marks its answers as unreliable when
there is too little signal.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

type ScriptCounts = Counter[str]
"""PEP 695 type alias: script name → number of characters."""

_MAX_ANALYSIS_CHARS = 2048

# Alphabetic words, lowercased, digits excluded.
_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)

# unicodedata.name() first token → script bucket. FULLWIDTH/HALFWIDTH
# variants are normalized before lookup in :func:`_script_of`.
_SCRIPT_NAMES = {
    "LATIN": "Latin",
    "CYRILLIC": "Cyrillic",
    "GREEK": "Greek",
    "ARABIC": "Arabic",
    "HEBREW": "Hebrew",
    "SYRIAC": "Syriac",
    "THAANA": "Thaana",
    "DEVANAGARI": "Devanagari",
    "BENGALI": "Bengali",
    "GURMUKHI": "Gurmukhi",
    "GUJARATI": "Gujarati",
    "ORIYA": "Oriya",
    "TAMIL": "Tamil",
    "TELUGU": "Telugu",
    "KANNADA": "Kannada",
    "MALAYALAM": "Malayalam",
    "SINHALA": "Sinhala",
    "THAI": "Thai",
    "LAO": "Lao",
    "TIBETAN": "Tibetan",
    "MYANMAR": "Myanmar",
    "GEORGIAN": "Georgian",
    "ARMENIAN": "Armenian",
    "ETHIOPIC": "Ethiopic",
    "KHMER": "Khmer",
    "MONGOLIAN": "Mongolian",
    "YI": "Yi",
    "HIRAGANA": "Kana",
    "KATAKANA": "Kana",
    "HANGUL": "Hangul",
    "CJK": "Han",
    "BOPOMOFO": "Han",
}

# Scripts are mapped directly to a single language unless the script hosts a
# pool of candidate languages (see ``STOPWORDS``).
SCRIPT_CANDIDATES: dict[str, tuple[str, ...]] = {
    "Greek": ("el",),
    "Hebrew": ("he",),
    "Syriac": ("syc",),
    "Thaana": ("dv",),
    "Bengali": ("bn",),
    "Gurmukhi": ("pa",),
    "Gujarati": ("gu",),
    "Oriya": ("or",),
    "Tamil": ("ta",),
    "Telugu": ("te",),
    "Kannada": ("kn",),
    "Malayalam": ("ml",),
    "Sinhala": ("si",),
    "Thai": ("th",),
    "Lao": ("lo",),
    "Tibetan": ("bo",),
    "Myanmar": ("my",),
    "Georgian": ("ka",),
    "Armenian": ("hy",),
    "Ethiopic": ("am",),
    "Khmer": ("km",),
    "Mongolian": ("mn",),
    "Yi": ("ii",),
    "Devanagari": ("hi", "mr", "ne"),
    "Arabic": ("ar", "fa", "ur"),
    "Cyrillic": ("ru", "uk", "bg", "sr", "mk"),
    "Latin": (
        "en",
        "es",
        "fr",
        "de",
        "it",
        "pt",
        "nl",
        "sv",
        "da",
        "no",
        "fi",
        "is",
        "pl",
        "cs",
        "sk",
        "hu",
        "ro",
        "tr",
        "et",
        "lv",
        "lt",
        "sl",
        "hr",
        "ca",
        "gl",
        "eu",
        "sq",
        "cy",
        "id",
        "ms",
        "vi",
        "tl",
    ),
}

# Kana → Japanese, Hangul → Korean, Han-only → Chinese.
_EAST_ASIAN_MIN_SHARE = {"Kana": 0.02, "Hangul": 0.15, "Han": 0.15}

# Language-specific diacritic letters; found letters add scoring bonus.
SPECIAL_LETTERS: dict[str, str] = {
    "es": "ñ¿¡",
    "fr": "çàèùêâôœîïû",
    "de": "äöüß",
    "it": "àèìòù",
    "pt": "ãõçâê",
    "sv": "åäö",
    "da": "æøå",
    "no": "æøå",
    "fi": "åäö",
    "is": "þðæö",
    "pl": "ąćęłńśźż",
    "cs": "ěščřžůý",
    "sk": "ľĺŕťžôäň",
    "sl": "čšž",
    "hr": "čćžšđ",
    "ca": "ç·",
    "gl": "ñ",
    "et": "õäöü",
    "lv": "āčēģīķļņšūž",
    "lt": "ąčęėįšųūž",
    "ro": "ășțîâ",
    "tr": "şğçöüı",
    "sq": "ëç",
    "cy": "ŵŷ",
    "vi": "ơưđ",
    "hu": "őű",
    "uk": "іїєґ",
    "bg": "щъ",
    "ru": "ыэё",
    "sr": "ђћњљ",
    "mk": "ѓќѕ",
    "fa": "پچژگ",
    "ur": "ٹڈڑںےھ",
    "mr": "ळ",
}

#: Lowercase stopwords per language, used only inside multi-language scripts.
STOPWORDS: dict[str, frozenset[str]] = {
    "en": frozenset(
        "the of and to in is was for that with this on are not but have from they their what when which about would there just".split()
    ),
    "es": frozenset(
        "de la que el en los del las una por para como más pero sus este esta cuando sin sobre también hay desde todo entre ellos ella yo mi muy".split()
    ),
    "fr": frozenset(
        "le la les de et à il je son que qui ce dans du elle au pour par sur plus nous comme mais avec tout où sans leur pas".split()
    ),
    "de": frozenset(
        "die der und in den von zu das mit sich des auf für ist im dem nicht ein eine als auch es an werden aus er hat dass sie wird".split()
    ),
    "it": frozenset(
        "di che il la un per una sono si ho lo non le ti con come cosa se io hanno del ma anche più questa quello della".split()
    ),
    "pt": frozenset(
        "do da em um para com não uma os na por mais as dos como mas ao ele das à seu sua ou quando muito também".split()
    ),
    "nl": frozenset(
        "de het een en van in op zijn niet met aan te voor er maar heb je die als ook om werd door zo dit mij zij dat wat".split()
    ),
    "sv": frozenset(
        "och att det som en på är av inte för till med den har om vi ett jag han hon från sig nu men när kan så vad".split()
    ),
    "da": frozenset(
        "og det er en på af ikke til med som for den har om vi et jeg han hun fra sig nu men når kan så hvad".split()
    ),
    "no": frozenset(
        "og det er en på av ikke til med som for den har om vi et jeg han hun fra seg nå men når kan så hva".split()
    ),
    "fi": frozenset(
        "ja on että ei hän se jotka kuin mutta olisi sen kaikki myös vielä ovat niin tämä kun me joka voi he".split()
    ),
    "is": frozenset("og að sem ekki til með eru hann hún þá er ég við af í frá þetta því um".split()),
    "et": frozenset("ja on ei et see kui aga mis siis ning oli tema need neid selle sellest veidi samuti".split()),
    "lv": frozenset("un ir ka nav tas kā bet kas tad arī bija viņš viņa šie šos par no līdz".split()),
    "lt": frozenset("ir yra ne kad tai šis kaip bet kuris tada taip buvo kai kurie jis ji šios nuo iki apie".split()),
    "pl": frozenset(
        "nie się jest że do na to jak ale co tak ja on ona jego oraz przez który było dla aby gdy ten ta te tylko albo".split()
    ),
    "cs": frozenset(
        "je že na se do ale jak co tak ne on ona jego který kteří bylo pro aby když ten ta ty jen nebo jejich jsme tento".split()
    ),
    "sk": frozenset(
        "je že na sa do ale ako čo tak nie on ona jeho tej ktorý ktorí bolo pre aby keď ten tá ty len alebo ich sme tento".split()
    ),
    "sl": frozenset("je da na se ki so za pa kot pri ampak če vse kar zato ker bila bil bo bodo te ta".split()),
    "hr": frozenset("je da na se i za su bi koji koja koje nije ali kad jer ovo to taj ta te samo ili".split()),
    "ca": frozenset(
        "de la que el en les del una per amb no es com més però són això molt quan també tot entre altres aquest".split()
    ),
    "gl": frozenset("do da en un con non unha os no se na por máis como mais ao el dos cando sobre entre para".split()),
    "eu": frozenset("da eta bat ez dira baina hori nire gu asko orain gero oso honetan gisa batez".split()),
    "sq": frozenset("dhe në është një që nga për me jo por kanë ky kjo atë ai ajo të shumë kur ku".split()),
    "cy": frozenset("a yn y mae nid ac o i ar gan bod wedi fel ond beth pan ble hyn hynny".split()),
    "hu": frozenset("az egy hogy nem is meg csak de mint még volt van és ilyen olyan mert alatt felé közé".split()),
    "tr": frozenset(
        "bir ve bu için ile olarak değil daha çok ama olan gibi kadar sonra önce bunu şey her yok var benim ben sen".split()
    ),
    "id": frozenset(
        "yang dan di dengan untuk tidak ini dari dalam akan pada juga oleh adalah bisa bahwa karena saat atau sudah".split()
    ),
    "ms": frozenset(
        "yang dan di dengan untuk tidak ini dari dalam akan pada juga oleh adalah boleh kerana ketika atau sudah itu".split()
    ),
    "vi": frozenset("của và là không một các được người có trong khi đó này những cho về đã nhưng với nếu".split()),
    "tl": frozenset("ang ng sa mga na ay may hindi si ni para kung ito pero dahil nang rin din po".split()),
    "ru": frozenset(
        "не что и на я с он как а то все она так его но да ты у же вы за бы по только мне было от меня еще нет из ему теперь когда даже если уже или ни быть был до там потом себя они тут где есть надо для мы их чем была сам этот мой здесь".split()
    ),
    "uk": frozenset(
        "і на що не до з це за від але у або як цей ця ці його її їх них який яка які було є щоб також коли якщо".split()
    ),
    "bg": frozenset(
        "че за от на се са да е с по но при има ще към които тази този тях съм такъв нещо само все всяка".split()
    ),
    "sr": frozenset(
        "је да на се за су би који која није али кад јер ово то тај та те само или са био била било".split()
    ),
    "mk": frozenset(
        "е на да од за се не дека тоа како ама кој која ова тој таа тие само или со овој некој треба сега".split()
    ),
    "ar": frozenset(
        "في من على أن إلى هذا كان التي الذي عن مع لا ما هو هي إذا كل أو قد بعد بين قبل عند لكن حتى كما غير منذ ولا إن ثم".split()
    ),
    "fa": frozenset(
        "که در از این است با برای ما شما آن یا اما اگر چون هر یک شده بود هست اینجا برخی بین همه وقتی چرا تا دوباره".split()
    ),
    "ur": frozenset("کے کا کی ہے ہیں سے میں نے نہیں ایک اور یہ تھا کیوں کب کہا جب تو وہ تم ہم آپ یہاں کچھ سب".split()),
    "hi": frozenset("का के की है में से यह हैं और को पर इस होता था कर गया नहीं तो भी किया एक बहुत जो ने रहा लिए".split()),
    "mr": frozenset("आहे आणि त्या त्याचा का की काय आहेत मध्ये या हा ही तो ती नाही झाले होते केले साठी पण जेव्हा".split()),
    "ne": frozenset("छ र गर्न भएको हुन्छ गर्दा यो त्यो उनी उनले हामी तपाईं नै पनि भने किन कहिले अझै".split()),
}


def _script_of(char: str) -> str:
    """Map a character to a script bucket via its Unicode name."""
    try:
        name = unicodedata.name(char)
    except (ValueError, TypeError):
        return ""
    if name.startswith(("FULLWIDTH", "HALFWIDTH")):
        name = " ".join(name.split()[1:])
    return _SCRIPT_NAMES.get(name.split(" ")[0], "")


def script_counts(text: str) -> ScriptCounts:
    """Count script buckets over the alphabetic characters of ``text``."""
    counts: ScriptCounts = Counter()
    for char in text[:_MAX_ANALYSIS_CHARS]:
        script = _script_of(char)
        if script:
            counts[script] += 1
    return counts


def rank_languages(text: str) -> list[tuple[str, float]]:
    """Rank candidate language codes for ``text``.

    Returns up to three ``(iso_code, confidence)`` tuples sorted by score,
    where confidence is a 0-100 heuristic. Empty list means "no signal".
    """
    text = text[:_MAX_ANALYSIS_CHARS]
    scripts = script_counts(text)
    if not scripts:
        return []

    # East-Asian scripts identify their languages almost unambiguously.
    total_chars = sum(scripts.values())
    for script, language in (("Kana", "ja"), ("Hangul", "ko"), ("Han", "zh")):
        share = scripts.get(script, 0) / total_chars
        if share >= _EAST_ASIAN_MIN_SHARE[script]:
            ranked: list[tuple[str, float]] = [(language, 95.0)]
            others = {"ja": ("zh", 60.0), "ko": ("zh", 40.0), "zh": ("ja", 30.0)}
            alt = others[language]
            if scripts.get("Han" if language != "zh" else "Kana", 0):
                ranked.append(alt)
            return ranked

    dominant = max(scripts, key=scripts.get)  # type: ignore[arg-type]
    candidates = SCRIPT_CANDIDATES.get(dominant)
    if not candidates:
        return []

    tokens = _WORD_RE.findall(text.lower())
    scores: dict[str, float] = {}
    for code in candidates:
        hits = sum(token in STOPWORDS.get(code, frozenset()) for token in tokens)
        bonus = sum(2.0 for ch in SPECIAL_LETTERS.get(code, "") if ch in text)
        scores[code] = hits + bonus
    if not tokens or max(scores.values(), default=0.0) <= 0.0:
        return []

    ordered = sorted(scores.items(), key=lambda item: -item[1])
    total_score = sum(score for _, score in ordered) or 1.0
    ranked = []
    for code, score in ordered[:3]:
        if score <= 0.0:
            break
        ranked.append((code, round(min(99.9, 100.0 * score / total_score), 1)))
    return ranked


def is_reliable(text: str) -> bool:
    """True when there is enough signal to trust a fallback answer.

    Either several space-separated words (Latin-style scripts) or a
    substantial run of identifiable script characters (CJK, Arabic, ...).
    """
    text = text[:_MAX_ANALYSIS_CHARS]
    tokens = _WORD_RE.findall(text)
    if len(tokens) >= 3:
        return True
    return sum(script_counts(text).values()) >= 12


def supported_language_names() -> list[str]:
    """Human-readable names of languages the fallback backend can consider."""
    from .langids import isoLangs

    names = []
    for codes in SCRIPT_CANDIDATES.values():
        for code in codes:
            entry = isoLangs.get(code)
            name = (entry or {}).get("name", code)
            names.append(name.split(";")[0].split(",")[0])
    return sorted(set(names))
