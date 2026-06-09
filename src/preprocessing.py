import re
import string
import nltk

from nltk import pos_tag
from nltk import word_tokenize
from nltk.tokenize import sent_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer

from src.exceptions import FileProcessingError, PreprocessingError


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

        for r in resources:
            nltk.download(r, quiet=True)

        cls.STOPWORDS = set(stopwords.words("english"))
        cls.STEMMER = PorterStemmer()
        cls.LEMMATIZER = WordNetLemmatizer()

        cls._initialized = True

    @classmethod
    def _remove_gutenberg_header_footer(cls, text: str) -> str:

        text = re.sub(
            r"(?is)\*\*\* START OF THE PROJECT GUTENBERG.*?\*\*\*",
            "",
            text
        )

        text = re.sub(
            r"(?is)\*\*\* END OF THE PROJECT GUTENBERG.*",
            "",
            text
        )

        return text

    @classmethod
    def _remove_boilerplate(cls, text: str) -> str:

        text = re.sub(
            r"(?is)transcriber's note:.*?(?=\n\n)",
            "",
            text
        )

        text = re.sub(
            r"\[illustration.*?\]",
            "",
            text,
            flags=re.IGNORECASE
        )

        return text

    @classmethod
    def _remove_table_of_contents(cls, text: str) -> str:

        match = re.search(
            r"(?i)\n\s*(chapter|chapitre)\s+[ivxlcdm\d]+\b",
            text
        )

        if match:
            return text[match.start():]

        return text

    @classmethod
    def _normalize_whitespace(cls, text: str) -> str:

        text = re.sub(r"\r\n?", "\n", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = re.sub(r"[ \t]+", " ", text)

        return text.strip()

    @classmethod
    def clean(cls, text: str, lower: bool = False) -> str:

        cls._initialize_nltk()

        try:
            text = cls._remove_gutenberg_header_footer(text)
            text = cls._remove_table_of_contents(text)
            text = cls._remove_boilerplate(text)
            text = cls._normalize_whitespace(text)

            if lower:
                text = text.lower()

            return text

        except Exception as e:
            raise PreprocessingError(f"Text cleaning failed: {e}")

    @classmethod
    def clean_file(cls, file_path, lower=False):

        try:
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()

            return cls.clean(content, lower=lower)

        except FileNotFoundError:
            raise FileProcessingError(f"File not found: {file_path}")

        except Exception as e:
            raise FileProcessingError(f"Unable to read file: {e}")

    @classmethod
    def split_chapters(cls, text: str) -> list[str]:

        text = cls.clean(text)

        parts = re.split(
            r"(?i)\n\s*(?=chapter\s+[ivxlcdm\d]+\b)",
            text
        )

        chapters = [
            p.strip()
            for p in parts
            if len(p.strip()) > 800
        ]

        return chapters if chapters else [text]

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
            tokens = sent_tokenize(text) if mode == "sentences" else word_tokenize(text)

            if remove_punct:
                tokens = [t for t in tokens if t not in string.punctuation]

            if lower:
                tokens = [t.lower() for t in tokens]

            if remove_stop:
                tokens = [t for t in tokens if t not in cls.STOPWORDS]

            if stem:
                tokens = [cls.STEMMER.stem(t) for t in tokens]

            return tokens

        except Exception as e:
            raise PreprocessingError(f"Tokenization failed: {e}")

    @classmethod
    def pos_tag_text(cls, text: str):
        cls._initialize_nltk()
        return pos_tag(word_tokenize(text))

    @classmethod
    def normalize(cls, text: str, stem: bool = False):

        cls._initialize_nltk()
        tokens = word_tokenize(text)

        if stem:
            return [cls.STEMMER.stem(t).lower() for t in tokens]

        pos_map = {"N": "n", "V": "v", "J": "a", "R": "r"}

        tagged = pos_tag(tokens)
        result = []

        for word, tag in tagged:
            wn_pos = pos_map.get(tag[0].upper(), "n")
            lemma = cls.LEMMATIZER.lemmatize(word, pos=wn_pos)
            result.append(lemma.lower())

        return result