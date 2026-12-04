"""Command line interface: ``goliplot <command> [options] [--input FILES]``.

Rewritten with a shared parent parser (the original injected ``--input``
into every subparser by poking argparse internals) and with the
``sentiment`` subcommand actually wired up — in the 15.10 series it parsed
fine but crashed because its handler was never registered.
"""

from __future__ import annotations

import logging
import pdb
import signal
import sys
import traceback
from argparse import ArgumentParser
from collections import Counter

from goliplot.base import Sequence, TextFile, TextFiles
from goliplot.detect import Detector, UnknownLanguage
from goliplot.downloader import Downloader
from goliplot.load import load_morfessor_model
from goliplot.mapping import CountedVocabulary
from goliplot.tag import NEChunker, POSTagger
from goliplot.tokenize import SentenceTokenizer, WordTokenizer
from goliplot.transliteration import Transliterator

if sys.platform == "posix":
    signal.signal(signal.SIGPIPE, signal.SIG_DFL)

logger = logging.getLogger(__name__)
LOGFORMAT = "%(asctime).19s %(levelname)s %(filename)s: %(lineno)s %(message)s"


def vocab_counter(args) -> None:
    if isinstance(args.input, TextFiles):
        v = CountedVocabulary.from_textfiles(args.input, workers=args.workers)
    else:
        v = CountedVocabulary.from_textfile(args.input, workers=args.workers)
    if args.min_count > 1:
        v = v.min_count(args.min_count)
    if args.most_freq > 0:
        v = v.most_frequent(args.most_freq)
    print(v)


def detect(args) -> None:
    for line in args.input:
        if line.strip():
            print(f"{Detector(line).language.name:<20}{line.strip()}")


def tag(tagger, args) -> None:
    for line in args.input:
        words = line.strip().split()
        line_annotations = [f"{w:<16}{p:<5}" for w, p in tagger.annotate(words)]
        print("\n".join(line_annotations))
        print()


def transliterate(args) -> None:
    t = Transliterator(source_lang=args.lang, target_lang=args.target)
    for line in args.input:
        words = line.strip().split()
        line_annotations = [f"{w:<16}{t.transliterate(w):<16}" for w in words]
        print("\n".join(line_annotations))
        print()


def morphemes(args) -> None:
    morfessor = load_morfessor_model(lang=args.lang)
    for line in args.input:
        words = line.strip().split()
        morphemes = [(w, "_".join(morfessor.viterbi_segment(w)[0])) for w in words]
        line_annotations = [f"{w:<16}{p:<5}" for w, p in morphemes]
        print("\n".join(line_annotations))
        print()


def ner_chunk(args) -> None:
    chunker = NEChunker(lang=args.lang)
    tag(chunker, args)


def pos_tag(args) -> None:
    tagger = POSTagger(lang=args.lang)
    tag(tagger, args)


def sentiment(args) -> None:
    from goliplot.text import Text

    for line in args.input:
        if line.strip():
            text = Text(line.strip())
            text.language = args.lang if args.lang != "detect" else None
            print(f"{text.polarity:<8.3f}{line.strip()}")


def cat(args) -> None:
    for line in args.input:
        print(line.strip())


def download(args) -> None:
    downloader = Downloader(server_index_url=args.server_index_url)
    if args.packages:
        for pkg_id in args.packages:
            rv = downloader.download(
                info_or_id=str(pkg_id),
                download_dir=args.dir,
                quiet=args.quiet,
                force=args.force,
                halt_on_error=args.halt_on_error,
            )
            if rv is False and args.halt_on_error:
                break
    else:
        downloader.download(
            download_dir=args.dir,
            quiet=args.quiet,
            force=args.force,
            halt_on_error=args.halt_on_error,
        )


def segment(args) -> None:
    lang = args.lang
    w_tokenizer = WordTokenizer(locale=lang)
    s_tokenizer = SentenceTokenizer(locale=lang)

    if args.only_sent:
        for line in args.input:
            seq = Sequence(line)
            if not seq.empty():
                print(s_tokenizer.transform(seq))
    elif args.only_word:
        for line in args.input:
            seq = Sequence(line)
            if not seq.empty():
                print(w_tokenizer.transform(seq))
    else:
        for line in args.input:
            seq = Sequence(line)
            sents = s_tokenizer.transform(seq)
            words = w_tokenizer.transform(seq)
            for tokenized_sent in words.split(sents):
                if not tokenized_sent.empty():
                    print(" ".join(tokenized_sent.tokens()))


def remove_escape(text: str) -> str:
    try:
        return text.encode("utf-8").decode("unicode-escape")
    except UnicodeDecodeError:
        return text


def debug(type_, value, tb) -> None:
    if hasattr(sys, "ps1") or not sys.stderr.isatty():
        sys.__excepthook__(type_, value, tb)
    else:
        traceback.print_exception(type_, value, tb)
        print("\n")
        pdb.pm()


def build_parser() -> ArgumentParser:
    parser = ArgumentParser(
        prog="goliplot",
        description="Multilingual tools for all languages.",
        conflict_handler="resolve",
    )
    common = ArgumentParser(add_help=False)
    common.add_argument("--lang", default="detect", help="language to be processed ('detect' to auto-detect)")
    common.add_argument("--delimiter", default="\\n", help="delimiter that separates documents, records or sentences")
    common.add_argument("--workers", default=1, type=int, help="number of parallel processes")
    common.add_argument("--input", nargs="*", type=TextFile, default=None, help="input files (default: stdin)")
    parser.add_argument("-l", "--log", dest="log", help="log verbosity level", default="INFO")
    parser.add_argument(
        "--debug", dest="debug", action="store_true", default=False, help="drop a debugger if an exception is raised"
    )

    subparsers = parser.add_subparsers(title="tools", description="multilingual tools for all languages", required=True)

    detector = subparsers.add_parser("detect", parents=[common], help="detect the language(s) used in text")
    detector.set_defaults(func=detect)

    morph = subparsers.add_parser("morph", parents=[common], help="split words into morphemes (Morfessor)")
    morph.set_defaults(func=morphemes)

    tokenizer = subparsers.add_parser("tokenize", parents=[common], help="tokenize text into sentences and words")
    group1 = tokenizer.add_mutually_exclusive_group()
    group1.add_argument(
        "--only-sent", default=False, action="store_true", help="segment sentences without word tokenization"
    )
    group1.add_argument(
        "--only-word", default=False, action="store_true", help="tokenize words without sentence segmentation"
    )
    tokenizer.set_defaults(func=segment)

    downloader = subparsers.add_parser("download", help="download goliplot resources and models")
    downloader.add_argument("packages", nargs="*", help="packages to be downloaded")
    downloader.add_argument("--dir", dest="dir", help="download package to directory DIR", metavar="DIR")
    downloader.add_argument("--quiet", dest="quiet", action="store_true", default=False, help="work quietly")
    downloader.add_argument(
        "--force", dest="force", action="store_true", default=False, help="download even if already installed"
    )
    downloader.add_argument(
        "--exit-on-error", dest="halt_on_error", action="store_true", default=False, help="exit if an error occurs"
    )
    downloader.add_argument("--url", dest="server_index_url", default=None, help="download server index url")
    downloader.set_defaults(func=download)

    counter = subparsers.add_parser("count", parents=[common], help="count word frequency in a corpus")
    group2 = counter.add_mutually_exclusive_group()
    group2.add_argument("--min-count", type=int, default=1, help="ignore all words that appear <= min_count times")
    group2.add_argument("--most-freq", type=int, default=-1, help="consider only the most frequent k words")
    counter.set_defaults(func=vocab_counter)

    catter = subparsers.add_parser("cat", parents=[common], help="print the contents of the input to the screen")
    catter.set_defaults(func=cat)

    ner = subparsers.add_parser("ner", parents=[common], help="named entity recognition chunking")
    ner.set_defaults(func=ner_chunk)

    pos = subparsers.add_parser("pos", parents=[common], help="part of speech tagger")
    pos.set_defaults(func=pos_tag)

    trans = subparsers.add_parser(
        "transliteration", parents=[common], help="rewrite the input in the target language script"
    )
    trans.add_argument("--target", default="en", help="language code of the target language")
    trans.set_defaults(func=transliterate)

    senti = subparsers.add_parser(
        "sentiment", parents=[common], help="classify text into positive and negative polarity"
    )
    senti.set_defaults(func=sentiment)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    numeric_level = getattr(logging, args.log.upper(), None)
    logging.basicConfig(format=LOGFORMAT)
    logger.setLevel(numeric_level if isinstance(numeric_level, int) else logging.INFO)

    if getattr(args, "debug", False):
        sys.excepthook = debug

    language_agnostic = {detect, vocab_counter}

    if args.func != download:
        if not args.input:
            args.input = [TextFile(sys.stdin.fileno())]
        if len(args.input) > 1:
            args.input = TextFiles(args.input)
        else:
            args.input = args.input[0]

        if args.lang == "detect" and args.func not in language_agnostic:
            header = 4096
            text = args.input.peek(header)
            try:
                lang = Detector(text).language
                args.lang = lang.code
                logger.info("Language %s is detected while reading the first %d bytes.", lang.name, lang.read_bytes)
            except UnknownLanguage:
                # Unusable input for detection (numbers, empty file, ...):
                # warn and keep a usable default instead of aborting.
                logger.warning("Language detection failed on the first %d bytes; falling back to 'en'.", header)
                args.lang = "en"

        args.delimiter = remove_escape(args.delimiter)
        args.input.delimiter = args.delimiter

    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
