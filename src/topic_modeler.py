import re
import nltk

from nltk.corpus import stopwords

from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer

from cache.cache_manager import load, save
from src.preprocessing import TextProcessor

class TopicModeler:

    STOPWORDS = set(
        stopwords.words("english")
    ) | {
        "said",
        "would",
        "could",
        "one",
        "two",
        "little",
        "know",
        "see",
        "came",
        "went",
        "thing",
        "things",
        "thought",
        "say",
        "look",
        "looked",
        "way",
        "time",
        "let",
        "come",
        "go",
        "going",
        "made",
        "make",
        "much",
        "well",
        "oh",
        "yes",
        "no"
    }

    @staticmethod
    def segment_text(
        text: str,
        max_chars: int = 2000
    ) -> list[str]:

        sections = []
        current_section = []
        current_length = 0

        sentences = re.split(
            r'(?<=[.!?])\s+',
            text
        )

        for sentence in sentences:

            sentence = sentence.strip()

            if not sentence:
                continue

            if (
                current_length + len(sentence)
                > max_chars
                and current_section
            ):
                sections.append(
                    " ".join(current_section)
                )

                current_section = [sentence]
                current_length = len(sentence)

            else:
                current_section.append(sentence)
                current_length += len(sentence)

        if current_section:
            sections.append(
                " ".join(current_section)
            )

        return sections

    @staticmethod
    def _prepare_tokens(
        section: str
    ) -> list[str]:

        tokens = TextProcessor.tokenize(
            section,
            remove_punct=True,
            remove_stop=True
        )

        tagged = nltk.pos_tag(tokens)

        filtered = []

        for word, tag in tagged:

            word = word.lower()

            if word in TopicModeler.STOPWORDS:
                continue

            if len(word) < 3:
                continue

            if tag.startswith(
                ("NN", "JJ")
            ):
                filtered.append(word)

        return filtered

    @staticmethod
    def analyze_topics(
        text: str,
        book_id: int = None,
        section_size: int = 2000,
        n_topics: int = 5,
        n_words: int = 10
    ) -> dict[int, list[str]]:

        if book_id is not None:

            cached = load(
                "topics",
                book_id
            )

            if cached:
                return cached

        if not text.strip():
            return {}

        sections = TopicModeler.segment_text(
            text,
            max_chars=section_size
        )

        if len(sections) < n_topics:
            n_topics = max(
                1,
                len(sections)
            )

        processed_docs = []

        for section in sections:

            tokens = (
                TopicModeler._prepare_tokens(
                    section
                )
            )

            if tokens:

                processed_docs.append(
                    " ".join(tokens)
                )

        if not processed_docs:
            return {}

        vectorizer = CountVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.8
        )

        doc_term_matrix = (
            vectorizer.fit_transform(
                processed_docs
            )
        )

        lda = LatentDirichletAllocation(
            n_components=n_topics,
            random_state=42,
            learning_method="batch"
        )

        lda.fit(doc_term_matrix)

        feature_names = (
            vectorizer.get_feature_names_out()
        )

        topics = {}

        for topic_idx, topic in enumerate(
            lda.components_
        ):

            top_indices = (
                topic.argsort()[-n_words:][::-1]
            )

            words = [
                feature_names[i]
                for i in top_indices
            ]

            topics[
                topic_idx + 1
            ] = words

        if book_id is not None:

            save(
                "topics",
                book_id,
                topics
            )

        return topics