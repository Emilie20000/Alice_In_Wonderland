import re
import string
import nltk

from nltk import pos_tag
from nltk import word_tokenize

from nltk.corpus import stopwords

from nltk.stem import (
    PorterStemmer,
    WordNetLemmatizer
)

from src.exceptions import (
    FileProcessingError,
    PreprocessingError
)


class TextProcessor:

    _initialized = False

    @classmethod
    def _initialize_nltk(cls):

        if cls._initialized:
            return

        resources = [
            "stopwords",
            "punkt",
            "averaged_perceptron_tagger",
            "wordnet",
            "omw-1.4"
        ]

        for resource in resources:
            nltk.download(resource, quiet=True)

        cls.STOPWORDS = set(stopwords.words("english"))
        cls.STEMMER = PorterStemmer()

        cls._initialized = True

    @classmethod
    def clean(cls, text: str, lower: bool = False) -> str:

        cls._initialize_nltk()

        try:

            cleaned = text

            start_marker = "*** START OF THE PROJECT GUTENBERG"

            if start_marker in cleaned:

                start_pos = cleaned.find(start_marker)

                cleaned = cleaned[start_pos + len(start_marker):]

                next_newline = cleaned.find("\n")

                if next_newline != -1:
                    cleaned = cleaned[next_newline + 1:]
                else:
                    cleaned = cleaned.lstrip()

            end_marker = "*** END OF THE PROJECT GUTENBERG"

            if end_marker in cleaned:

                end_pos = cleaned.find(end_marker)

                cleaned = cleaned[:end_pos]

            cleaned = re.sub(r"\s+", " ", cleaned)

            if lower:
                cleaned = cleaned.lower()

            return cleaned.strip()

        except Exception as e:
            raise PreprocessingError(
                f"Text cleaning failed: {e}"
            )

    @classmethod
    def clean_file(cls, file_path: str, lower: bool = False) -> str:

        try:

            with open(
                file_path,
                "r",
                encoding="utf-8"
            ) as f:

                content = f.read()

            return cls.clean(
                content,
                lower=lower
            )

        except FileNotFoundError:
            raise FileProcessingError(
                f"File not found: {file_path}"
            )

        except Exception as e:
            raise FileProcessingError(
                f"Unable to read file: {e}"
            )

    @classmethod
    def tokenize(
        cls,
        text: str,
        mode="words",
        remove_stop=False,
        remove_punct=False,
        stem=False,
        lower=True
    ):

        cls._initialize_nltk()

        try:

            text = (
                text
                .replace("\n", " ")
                .replace("\r", " ")
            )

            if mode == "sentences":

                raw_tokens = re.split(
                    r"(?<=[.!?])\s+",
                    text
                )

                tokens = [
                    t.strip()
                    for t in raw_tokens
                    if t.strip()
                ]

            else:

                temp_text = re.sub(
                    r"[^\w\s]",
                    " ",
                    text
                )

                tokens = temp_text.split()

                tokens = [
                    t
                    for t in tokens
                    if t
                ]

            if remove_punct:

                tokens = [
                    t
                    for t in tokens
                    if not all(
                        char in string.punctuation
                        for char in t
                    )
                ]

            if remove_stop:

                tokens = [
                    t
                    for t in tokens
                    if t.lower()
                    not in cls.STOPWORDS
                ]

            if lower:
                tokens = [
                    t.lower()
                    for t in tokens
                ]

            if stem:

                tokens = [
                    cls.STEMMER.stem(t)
                    for t in tokens
                ]

            return tokens

        except Exception as e:
            raise PreprocessingError(
                f"Tokenization failed: {e}"
            )

    @classmethod
    def pos_tag_text(cls, text: str):

        cls._initialize_nltk()

        try:

            tokens = re.findall(
                r"\w+[^\w\s]*|[^\w\s]+",
                text
            )

            tokens = [
                t
                for t in tokens
                if t
            ]

            return pos_tag(tokens)

        except Exception as e:
            raise PreprocessingError(
                f"POS tagging failed: {e}"
            )

    @classmethod
    def normalize(
        cls,
        text: str,
        stem=False
    ):

        cls._initialize_nltk()

        try:

            tokens = word_tokenize(text)

            if stem:

                return [
                    cls.STEMMER.stem(token).lower()
                    for token in tokens
                ]

            lemmatizer = WordNetLemmatizer()

            tagged = pos_tag(tokens)

            normalized_tokens = []

            pos_map = {
                "N": "n",
                "V": "v",
                "J": "a",
                "R": "r"
            }

            for word, tag in tagged:

                nltk_pos = tag[0].upper()

                wordnet_pos = pos_map.get(
                    nltk_pos,
                    "n"
                )

                lemma = lemmatizer.lemmatize(
                    word,
                    pos=wordnet_pos
                )

                normalized_tokens.append(
                    lemma.lower()
                )

            return normalized_tokens

        except Exception as e:
            raise PreprocessingError(
                f"Normalization failed: {e}"
            )