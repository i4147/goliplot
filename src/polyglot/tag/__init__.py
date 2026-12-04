"""POS tagger and named-entity chunker."""

from .base import NEChunker, POSTagger, get_ner_tagger, get_pos_tagger

__all__ = ["NEChunker", "POSTagger", "get_pos_tagger", "get_ner_tagger"]
