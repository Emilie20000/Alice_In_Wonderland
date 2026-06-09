import re
import nltk
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity

from cache.cache_manager import load, save
from src.preprocessing import TextProcessor
from src.entity_extractor import EntityExtractor
from src.topic_modeler import TopicModeler

class Summarizer:

    @staticmethod
    def _clean_text(text: str) -> str:
        text = re.sub(r"\r\n?", "\n", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = re.sub(r"[ \t]+", " ", text)
        return text.strip()

    @staticmethod
    def _sentences(text: str):
        return [
            s.strip()
            for s in nltk.sent_tokenize(text)
            if (
                    12 <= len(s.split()) <= 40
                    and '"' not in s
                    and "“" not in s
                    and "”" not in s
            )
        ]

    @staticmethod
    def summarize(
            text: str,
            n_sentences: int = 5,
            book_id: int = None
    ) -> str:

        if book_id is not None:

            cached = load(
                "summary",
                book_id
            )

            if cached:
                return cached

        text = Summarizer._clean_text(text)
        chapters = TextProcessor.split_chapters(text)
        preview_chapters = chapters[:3]
        preview_text = "\n\n".join(
            preview_chapters
        )

        sentences = Summarizer._sentences(
            preview_text
        )

        if len(sentences) <= n_sentences:
            return " ".join(sentences)

        preview_limit = min(
            len(sentences),
            max(
                50,
                int(len(sentences) * 0.25)
            )
        )

        sentences = sentences[:preview_limit]

        try:

            vectorizer = TfidfVectorizer(
                stop_words="english",
                max_df=0.85,
                min_df=2,
                ngram_range=(1, 2)
            )

            tfidf = vectorizer.fit_transform(
                sentences
            )

        except ValueError:

            return " ".join(
                sentences[:n_sentences]
            )

        n = len(sentences)
        final_scores = np.zeros(n)

        try:

            svd = TruncatedSVD(
                n_components=min(
                    5,
                    tfidf.shape[0] - 1
                ),
                random_state=42
            )

            lsa = svd.fit_transform(
                tfidf
            )

            lsa_scores = np.sum(
                np.abs(lsa),
                axis=1
            )

            lsa_scores /= (
                    lsa_scores.max() + 1e-9
            )

            final_scores += (
                    0.35 * lsa_scores
            )

        except Exception:
            pass

        try:

            sim = cosine_similarity(
                tfidf
            )

            tr = np.ones(n)

            for _ in range(8):

                new = np.ones(n) * 0.15

                for i in range(n):
                    for j in range(n):

                        if i == j:
                            continue

                        new[i] += (
                                0.85
                                * sim[j][i]
                                * tr[j]
                        )

                tr = new

            tr /= (
                    tr.max() + 1e-9
            )

            final_scores += (
                    0.30 * tr
            )

        except Exception:
            pass

        try:

            topics = TopicModeler.analyze_topics(
                text,
                book_id=book_id,
                n_topics=5,
                n_words=10
            )

            topic_words = set()

            for words in topics.values():
                topic_words.update(
                    w.lower()
                    for w in words
                )

            topic_scores = np.zeros(n)

            for i, sentence in enumerate(
                    sentences
            ):
                lower = sentence.lower()

                topic_scores[i] = sum(
                    1
                    for word in topic_words
                    if word in lower
                )

            if topic_scores.max() > 0:
                topic_scores /= (
                    topic_scores.max()
                )

            final_scores += (
                    0.15 * topic_scores
            )

        except Exception:
            pass

        try:

            entities = (
                EntityExtractor.extract_entities(
                    text,
                    book_id
                )
            )

            important_entities = set()

            important_entities.update(
                e.lower()
                for e in entities.get(
                    "characters",
                    []
                )[:15]
            )

            important_entities.update(
                e.lower()
                for e in entities.get(
                    "locations",
                    []
                )[:10]
            )

            entity_scores = np.zeros(n)

            for i, sentence in enumerate(
                    sentences
            ):
                lower = sentence.lower()

                entity_scores[i] = sum(
                    1
                    for entity in important_entities
                    if entity in lower
                )

            if entity_scores.max() > 0:
                entity_scores /= (
                    entity_scores.max()
                )

            final_scores += (
                    0.35 * entity_scores
            )

        except Exception:
            pass

        for i, sentence in enumerate(
                sentences
        ):

            lower = sentence.lower()

            if (
                    '"' in sentence
                    or "“" in sentence
                    or "”" in sentence
            ):
                final_scores[i] -= 0.25

            if (
                    "will you" in lower
                    or "won't you" in lower
                    or "won’t you" in lower
            ):
                final_scores[i] -= 0.50

            if len(sentence.split()) < 10:
                final_scores[i] -= 0.10

        for i, sentence in enumerate(sentences):

            s = sentence.strip()

            if re.match(
                    r"(?i)^chapter\s+[ivxlcdm\d]+",
                    s
            ):
                final_scores[i] -= 5

            if (
                    len(s.split()) <= 6
                    and s.istitle()
            ):
                final_scores[i] -= 3

            letters = [c for c in s if c.isalpha()]
            if letters:
                upper_ratio = (
                        sum(
                            1 for c in letters
                            if c.isupper()
                        )
                        / len(letters)
                )

                if upper_ratio > 0.8:
                    final_scores[i] -= 3

            if not re.search(
                    r"[.!?]$",
                    s
            ):
                final_scores[i] -= 2

            if len(s.split()) < 5:
                final_scores[i] -= 2

        for i in range(n):

            pos = i / n
            if pos < 0.10:
                final_scores[i] += 0.80
            elif pos < 0.25:
                final_scores[i] += 0.50
            elif pos < 0.50:
                final_scores[i] += 0.20

        ranked = np.argsort(
            final_scores
        )[::-1]

        selected = []

        for idx in ranked:
            sentence = sentences[idx]
            redundant = False

            for kept in selected:
                sim_score = cosine_similarity(
                    vectorizer.transform(
                        [sentence]
                    ),
                    vectorizer.transform(
                        [kept]
                    )
                )[0][0]

                if sim_score > 0.80:
                    redundant = True
                    break

            if not redundant:
                selected.append(
                    sentence
                )

            if len(selected) >= n_sentences:
                break

        selected = sorted(
            selected,
            key=lambda s: sentences.index(s)
        )

        summary = " ".join(selected)

        if book_id is not None:
            save(
                "summary",
                book_id,
                summary
            )

        return summary