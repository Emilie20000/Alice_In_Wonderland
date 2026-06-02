from collections import Counter

from src.preprocessing import TextProcessor


class LexicalDiversityAnalyzer:

    @staticmethod
    def analyze(text):

        tokens = TextProcessor.tokenize(
            text,
            remove_punct=True
        )

        counts = Counter(tokens)

        tok = len(tokens)

        typ = len(counts)

        hap = sum(
            1
            for count in counts.values()
            if count == 1
        )

        return {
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