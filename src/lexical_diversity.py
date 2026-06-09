from collections import Counter

from cache.cache_manager import load, save
from src.preprocessing import TextProcessor


class LexicalDiversityAnalyzer:

    @staticmethod
    def analyze(
        text,
        book_id: int = None
    ):

        print("BOOK ID =", book_id)

        if book_id is not None:
            cached = load(
                "lexical_diversity",
                book_id
            )

            if cached:
                return cached

        tokens = TextProcessor.tokenize(
            text,
            remove_punct=True
        )

        counts = Counter(tokens)

        tok = len(tokens)

        if tok == 0:
            return {
                "tok": 0,
                "typ": 0,
                "hap": 0,
                "ttr": 0,
                "mwl": 0,
                "mwf": 0
            }

        typ = len(counts)

        hap = sum(
            1
            for count in counts.values()
            if count == 1
        )

        result = {
            "tok": tok,
            "typ": typ,
            "hap": hap,
            "ttr": round(typ / tok, 4),
            "mwl": round(
                sum(len(t) for t in tokens) / tok,
                4
            ),
            "mwf": round(tok / typ, 4)
        }

        if book_id is not None:
            save(
                "lexical_diversity",
                book_id,
                result
            )

        return result