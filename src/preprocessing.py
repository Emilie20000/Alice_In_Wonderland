import re
import string
import nltk

from nltk import pos_tag
from nltk import word_tokenize
from nltk.tokenize import sent_tokenize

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
            "punkt_tab",
            "averaged_perceptron_tagger",
            "wordnet",
            "omw-1.4"
        ]

        for resource in resources:
            nltk.download(
                resource,
                quiet=True
            )

        cls.STOPWORDS = set(
            stopwords.words("english")
        )

        cls.STEMMER = PorterStemmer()

        cls.LEMMATIZER = WordNetLemmatizer()

        cls._initialized = True

    @classmethod
    def _remove_gutenberg_header_footer(
        cls,
        text
    ):

        text = re.sub(
            r".*?\*\*\* START OF THE PROJECT GUTENBERG.*?\*\*\*",
            "",
            text,
            flags=re.DOTALL | re.IGNORECASE
        )

        text = re.sub(
            r"\*\*\* END OF THE PROJECT GUTENBERG.*",
            "",
            text,
            flags=re.DOTALL | re.IGNORECASE
        )

        return text

    @classmethod
    def _remove_table_of_contents(
        cls,
        text
    ):

        return re.sub(
            r"CONTENTS\s+.*?(CHAPTER\s+[IVXLC\d]+)",
            r"\1",
            text,
            flags=re.DOTALL | re.IGNORECASE
        )

    @classmethod
    def _remove_illustrations(
        cls,
        text
    ):

        return re.sub(
            r"\[Illustration.*?\]",
            "",
            text,
            flags=re.IGNORECASE
        )

    @classmethod
    def _remove_boilerplate(
        cls,
        text
    ):

        text = re.sub(
            r"Transcriber's Note:.*?(?=\n\n)",
            "",
            text,
            flags=re.DOTALL | re.IGNORECASE
        )

        return text

    @classmethod
    def _normalize_whitespace(
        cls,
        text
    ):

        text = re.sub(
            r"\r\n?",
            "\n",
            text
        )

        text = re.sub(
            r"\n{3,}",
            "\n\n",
            text
        )

        text = re.sub(
            r"[ \t]+",
            " ",
            text
        )

        return text.strip()

    @classmethod
    def clean(
        cls,
        text,
        lower=False
    ):

        cls._initialize_nltk()

        try:

            text = cls._remove_gutenberg_header_footer(
                text
            )

            text = cls._remove_table_of_contents(
                text
            )

            text = cls._remove_illustrations(
                text
            )

            text = cls._remove_boilerplate(
                text
            )

            text = cls._normalize_whitespace(
                text
            )

            if lower:
                text = text.lower()

            return text

        except Exception as e:

            raise PreprocessingError(
                f"Text cleaning failed: {e}"
            )

    @classmethod
    def clean_file(
        cls,
        file_path,
        lower=False
    ):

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
        text,
        mode="words",
        remove_stop=False,
        remove_punct=False,
        stem=False,
        lower=True
    ):

        cls._initialize_nltk()

        try:

            if mode == "sentences":

                tokens = sent_tokenize(text)

            else:

                tokens = word_tokenize(text)

            if remove_punct:

                tokens = [
                    token
                    for token in tokens
                    if token not in string.punctuation
                ]

            if lower:

                tokens = [
                    token.lower()
                    for token in tokens
                ]

            if remove_stop:

                tokens = [
                    token
                    for token in tokens
                    if token.lower()
                    not in cls.STOPWORDS
                ]

            if stem:

                tokens = [
                    cls.STEMMER.stem(token)
                    for token in tokens
                ]

            return tokens

        except Exception as e:

            raise PreprocessingError(
                f"Tokenization failed: {e}"
            )

    @classmethod
    def pos_tag_text(
        cls,
        text
    ):

        cls._initialize_nltk()

        try:

            tokens = word_tokenize(text)

            return pos_tag(tokens)

        except Exception as e:

            raise PreprocessingError(
                f"POS tagging failed: {e}"
            )

    @classmethod
    def normalize(
        cls,
        text,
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

            pos_map = {
                "N": "n",
                "V": "v",
                "J": "a",
                "R": "r"
            }

            tagged = pos_tag(tokens)

            normalized = []

            for word, tag in tagged:

                wn_pos = pos_map.get(
                    tag[0].upper(),
                    "n"
                )

                lemma = cls.LEMMATIZER.lemmatize(
                    word,
                    pos=wn_pos
                )

                normalized.append(
                    lemma.lower()
                )

            return normalized

        except Exception as e:

            raise PreprocessingError(
                f"Normalization failed: {e}"
            )

    @classmethod
    def split_chapters(
        cls,
        text
    ):

        chapters = re.split(
            r"\n\s*CHAPTER\s+[IVXLC\d]+\b",
            text,
            flags=re.IGNORECASE
        )

        return [
            chapter.strip()
            for chapter in chapters
            if chapter.strip()
        ]

