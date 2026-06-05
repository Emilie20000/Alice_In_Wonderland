import re

from collections import defaultdict

from flair.data import Sentence
from flair.models import SequenceTagger
from src.topic_modeler import TopicModeler
from cache.cache_manager import load, save
from src.entity_memory import (
    load_memory,
    save_memory,
    update_entity,
    get_best_label
)


class EntityExtractor:

    _tagger = None

    CHARACTER_LABELS = {"PER"}
    LOCATION_LABELS = {"LOC"}

    @classmethod
    def get_tagger(cls):
        if cls._tagger is None:
            cls._tagger = SequenceTagger.load(
                "flair/ner-english-fast"
            )

        return cls._tagger

    @staticmethod
    def normalize_entity(text: str) -> str:
        text = text.strip()
        text = re.sub(r"\s+", " ", text)
        text = re.sub(r"[.,;:!?]+$", "", text)

        return text

    @staticmethod
    def is_noise(entity: str) -> bool:
        e = entity.lower().strip()

        if len(e) < 2:
            return True

        if e.isdigit():
            return True

        if e in {
            "chapter",
            "book",
            "said",
            "sir",
            "mr",
            "mrs"
        }:
            return True

        return False

    @staticmethod
    def extract_entities(
        text: str,
        book_id: int = None,
        segment_size: int = 2000
    ) -> dict[str, list[str]]:

        cached = None
        if book_id is not None:
            cached = load("entities", book_id)

        if cached:
            return cached

        if not text.strip():
            return {
                "characters": [],
                "locations": []
            }

        tagger = EntityExtractor.get_tagger()

        memory = load_memory()

        sections = TopicModeler.segment_text(
            text,
            max_chars=segment_size
        )

        characters = defaultdict(int)
        locations = defaultdict(int)

        sentences = [
            Sentence(section)
            for section in sections
        ]

        tagger.predict(
            sentences,
            mini_batch_size=32
        )

        for sentence in sentences:

            for ent in sentence.get_spans("ner"):

                name = EntityExtractor.normalize_entity(
                    ent.text
                )

                if EntityExtractor.is_noise(name):
                    continue

                label = ent.get_label("ner").value

                learned_label = get_best_label(
                    memory,
                    name
                )

                if learned_label:
                    label = learned_label

                update_entity(
                    memory,
                    name,
                    label
                )

                if label == "PER":
                    characters[name] += 1

                elif label == "LOC":
                    locations[name] += 1

        save_memory(memory)

        for name in list(locations.keys()):

            if characters[name] > locations[name]:
                locations.pop(name)

        MIN_OCCURRENCE = 2

        final_characters = [
            name
            for name, count in characters.items()
            if count >= MIN_OCCURRENCE
        ]

        final_locations = [
            name
            for name, count in locations.items()
            if count >= MIN_OCCURRENCE
        ]

        final_characters.sort(
            key=lambda x: -characters[x]
        )

        final_locations.sort(
            key=lambda x: -locations[x]
        )

        result = {
            "characters": final_characters,
            "locations": final_locations
        }

        if book_id is not None:
            save("entities", book_id, result)

        return result