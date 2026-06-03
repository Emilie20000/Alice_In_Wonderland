from collections import Counter
from src.preprocessing import TextProcessor
import re

class TopicModeler:

    @staticmethod
    def segment_text(text: str, max_chars: int = 2000) -> list[str]:

        sections = []
        current_section = []
        current_length = 0
        sentences = re.split(r'(?<=[.!?])\s+', text)

        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue

            if current_length + len(sentence) > max_chars and current_section:
                sections.append(" ".join(current_section))
                current_section = [sentence]
                current_length = len(sentence)
            else:
                current_section.append(sentence)
                current_length += len(sentence)

        if current_section:
            sections.append(" ".join(current_section))

        return sections

    @staticmethod
    def analyze_topics(text: str, section_size: int = 2000) -> dict[int, list[str]]:

        if not text.strip():
            return {}

        sections = TopicModeler.segment_text(text, max_chars=section_size)

        result = {}

        for idx, section_text in enumerate(sections, start=1):
            tokens = TextProcessor.tokenize(
                section_text,
                remove_punct=True,
                remove_stop=True
            )

            if not tokens:
                continue

            freq_vector = Counter(tokens)
            top_10_items = freq_vector.most_common(10)
            top_10_words = [word for word, count in top_10_items]
            result[idx] = top_10_words

        return result