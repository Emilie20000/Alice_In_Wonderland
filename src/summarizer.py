import re
import nltk
import numpy as np

from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity

from src.entity_extractor import EntityExtractor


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
                    len(s.split()) > 10
                    and '"' not in s
                    and "“" not in s
                    and "”" not in s
            )
        ]

    @staticmethod
    def lsa_summary(text: str, n_sentences: int = 5) -> str:
        text = Summarizer._clean_text(text)
        sentences = Summarizer._sentences(text)

        if len(sentences) <= n_sentences:
            return " ".join(sentences)

        vectorizer = TfidfVectorizer(stop_words="english", max_df=0.9)
        try:
            tfidf = vectorizer.fit_transform(sentences)
        except ValueError:
            return " ".join(sentences[:n_sentences])

        n_components = min(5, tfidf.shape[0] - 1)
        svd = TruncatedSVD(n_components=n_components, random_state=42)

        lsa = svd.fit_transform(tfidf)

        scores = np.sum(np.abs(lsa), axis=1)

        top_idx = np.argsort(scores)[-n_sentences:]
        top_idx.sort()

        return " ".join(sentences[i] for i in top_idx)


    @staticmethod
    def textrank_summary(text: str, n_sentences: int = 5) -> str:
        text = Summarizer._clean_text(text)
        sentences = Summarizer._sentences(text)

        if len(sentences) <= n_sentences:
            return " ".join(sentences)

        vectorizer = TfidfVectorizer(stop_words="english")
        tfidf = vectorizer.fit_transform(sentences)

        sim_matrix = cosine_similarity(tfidf)

        scores = np.ones(len(sentences))

        for _ in range(10):
            new_scores = np.ones(len(sentences)) * 0.15
            for i in range(len(sentences)):
                for j in range(len(sentences)):
                    if i != j:
                        new_scores[i] += 0.85 * sim_matrix[j][i] * scores[j]
            scores = new_scores

        top_idx = np.argsort(scores)[-n_sentences:]
        top_idx.sort()

        return " ".join(sentences[i] for i in top_idx)

    @staticmethod
    def clustering_summary(text: str, n_sentences: int = 5) -> str:
        text = Summarizer._clean_text(text)
        sentences = Summarizer._sentences(text)

        if len(sentences) <= n_sentences:
            return " ".join(sentences)

        vectorizer = TfidfVectorizer(stop_words="english")
        tfidf = vectorizer.fit_transform(sentences)

        k = min(n_sentences, len(sentences))

        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = model.fit_predict(tfidf)

        summary = []

        for cluster_id in range(k):
            idx = np.where(labels == cluster_id)[0]
            if len(idx) == 0:
                continue

            centroid = model.cluster_centers_[cluster_id]
            best = idx[np.argmax(tfidf[idx].dot(centroid))]

            summary.append((best, sentences[best]))

        summary.sort()
        return " ".join(s for _, s in summary[:n_sentences])

    @staticmethod
    def lsa_with_entities(text: str, n_sentences: int = 5) -> str:
        text = Summarizer._clean_text(text)
        sentences = Summarizer._sentences(text)

        if len(sentences) <= n_sentences:
            return " ".join(sentences)

        vectorizer = TfidfVectorizer(stop_words="english", max_df=0.9)

        tfidf = vectorizer.fit_transform(sentences)

        svd = TruncatedSVD(n_components=min(5, tfidf.shape[0] - 1))
        lsa = svd.fit_transform(tfidf)

        lsa_scores = np.sum(np.abs(lsa), axis=1)

        entities = EntityExtractor.extract_entities(text)
        entity_list = entities.get("characters", []) + entities.get("locations", [])
        entity_counts = Counter(entity_list)

        final_scores = []

        for i, sent in enumerate(sentences):
            entity_score = 0

            for e in entity_counts:
                if e.lower() in sent.lower():
                    entity_score += entity_counts[e]

            if len(sent.split()) < 15:
                entity_score *= 0.3

            final = (
                    0.6 * lsa_scores[i]
                    + 0.2 * entity_score
            )
            final_scores.append((final, i))

        top = sorted(final_scores, reverse=True)[:n_sentences]
        idx = sorted(i for _, i in top)

        return " ".join(sentences[i] for i in idx)

    @staticmethod
    def hierarchical_summary(chapters: list, n_sentences: int = 5) -> str:
        if not isinstance(chapters, list):
            raise ValueError("chapters must be a list")

        partials = []

        for chapter in chapters:
            if isinstance(chapter, str):
                partials.append(Summarizer.lsa_summary(chapter, 2))

        combined = " ".join(partials)

        return Summarizer.lsa_with_entities(combined, n_sentences)

    @staticmethod
    def summarize(
        text: str,
        chapters: list = None,
        n_sentences: int = 5,
        method: str = "lsa"
    ) -> str:

        if method == "textrank":
            return Summarizer.textrank_summary(text, n_sentences)

        elif method == "clustering":
            return Summarizer.clustering_summary(text, n_sentences)

        elif method == "hierarchical" and chapters:
            return Summarizer.hierarchical_summary(chapters, n_sentences)

        else:
            return Summarizer.lsa_summary(text, n_sentences)