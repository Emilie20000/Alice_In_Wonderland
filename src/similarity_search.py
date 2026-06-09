import csv
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from cache.cache_manager import load, save
from src.preprocessing import TextProcessor

CATALOG_PATH = "data/pg_catalog.csv"
MODEL_PATH = Path(".bookworm_cache/tfidf_model.pkl")
MODEL_PATH.parent.mkdir(exist_ok=True)


class SimilaritySearch:

    @staticmethod
    def load_books():
        books = []
        seen = set()

        with open(CATALOG_PATH, newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            next(reader, None)

            for row in reader:
                if not row:
                    continue

                try:
                    book_id = int(row[0])
                except ValueError:
                    continue

                title = row[3] if len(row) > 3 else ""
                author = row[5] if len(row) > 5 else ""

                categories = row[8:] if len(row) > 8 else []
                categories = " ".join(
                    c.strip() for c in categories if c.strip()
                )

                key = (title.strip().lower(), author.strip().lower())
                if key in seen:
                    continue
                seen.add(key)

                text = f"{title} {author} {categories}"

                books.append(
                    (book_id, title, categories, text)
                )

        return books

    @staticmethod
    def _build_model():
        books = SimilaritySearch.load_books()

        ids = [b[0] for b in books]
        titles = [b[1] for b in books]
        categories = [b[2] for b in books]
        texts = [b[3] for b in books]

        texts = [
            TextProcessor.clean(t, lower=True)
            for t in texts
        ]

        vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 3),
            min_df=2,
            max_df=0.9,
            max_features=50000
        )

        X = vectorizer.fit_transform(texts)

        return ids, titles, categories, X

    @staticmethod
    def _get_model():
        if MODEL_PATH.exists():
            data = joblib.load(MODEL_PATH)
            return data["ids"], data["titles"], data["categories"], data["X"]

        ids, titles, categories, X = SimilaritySearch._build_model()

        joblib.dump(
            {
                "ids": ids,
                "titles": titles,
                "categories": categories,
                "X": X
            },
            MODEL_PATH
        )

        return ids, titles, categories, X

    @staticmethod
    def find_similar(book_id, top_n=5):

        print("BOOK ID =", book_id)

        cached = load("similar_books", book_id)

        if cached:
            return cached

        ids, titles, categories, X = SimilaritySearch._get_model()

        id_to_idx = {bid: i for i, bid in enumerate(ids)}

        if book_id not in id_to_idx:
            raise ValueError(f"Book {book_id} not found")

        idx = id_to_idx[book_id]

        query_vec = X[idx]
        scores = cosine_similarity(query_vec, X).ravel()

        ranked = sorted(
            enumerate(scores),
            key=lambda x: x[1],
            reverse=True
        )

        ranked = [
            (i, s) for i, s in ranked if i != idx
        ]

        seen_titles = set()
        filtered = []

        for i, score in ranked:
            title_norm = titles[i].lower().strip()

            if title_norm in seen_titles:
                continue

            seen_titles.add(title_norm)
            filtered.append((i, score))

            if len(filtered) >= top_n:
                break

        result = [
            titles[i]
            for i, score in filtered
        ]

        save("similar_books", book_id, result)

        return result