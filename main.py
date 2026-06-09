#!/usr/bin/env python3

import argparse
import os
import sys

from src.catalog import Catalog
from src.downloader import Downloader
from src.entity_extractor import EntityExtractor
from src.exceptions import (BookwormError)
from src.lexical_diversity import LexicalDiversityAnalyzer
from src.models.book_card import BookCard
from src.preprocessing import TextProcessor
from src.topic_modeler import TopicModeler
from src.similarity_search import SimilaritySearch
from src.summarizer import Summarizer

CATALOG_PATH = "data/pg_catalog.csv"


def read_input(input_value):

    if os.path.isfile(input_value):

        with open(
            input_value,
            "r",
            encoding="utf-8"
        ) as f:

            return f.read()

    return input_value

def get_book_filepath(book_id):
    filepath = f"books/{book_id}.txt"

    if not os.path.isfile(filepath):
        try:
            filepath = Downloader.download(book_id)
        except Exception as e:
            raise BookwormError(
                f"Unable to download book {book_id}: {e}"
            )

    return filepath


def main():

    parser = argparse.ArgumentParser(
        prog="bookworm.py"
    )

    group = parser.add_mutually_exclusive_group(
        required=True
    )

    group.add_argument(
        "--info",
        metavar="ID",
        type=int
    )

    group.add_argument(
        "--download",
        metavar="ID",
        type=int
    )

    group.add_argument(
        "--clean",
        metavar="TEXT"
    )

    group.add_argument(
        "--tokenize",
        metavar="TEXT"
    )

    group.add_argument(
        "--postag",
        metavar="TEXT"
    )

    group.add_argument(
        "--normalize",
        metavar="TEXT"
    )

    group.add_argument(
        "--lexdiv",
        metavar="ID",
        type=int
    )

    group.add_argument(
        "--topics",
        metavar="ID",
        type=int,
    )

    group.add_argument(
        "--entities",
        metavar="ID",
        type=int
    )

    group.add_argument(
        "--card",
        metavar="ID",
        type=int
    )

    group.add_argument(
        "--similar",
        metavar="ID",
        type=int
    )

    group.add_argument(
        "--summarize",
        metavar="ID",
        type=int
    )

    parser.add_argument(
        "--lower",
        action="store_true"
    )

    parser.add_argument(
        "--sent",
        action="store_true"
    )

    parser.add_argument(
        "--stop",
        action="store_true"
    )

    parser.add_argument(
        "--punct",
        action="store_true"
    )

    parser.add_argument(
        "--stem",
        action="store_true"
    )

    args = parser.parse_args()

    try:

        if args.info:

            catalog = Catalog(
                CATALOG_PATH
            )

            book = catalog.get_book(
                args.info
            )

            print(book)

        elif args.download:

            path = Downloader.download(
                args.download
            )

            print(
                f"Book downloaded: {path}"
            )

        elif args.clean:

            if os.path.isfile(args.clean):

                result = TextProcessor.clean_file(
                    args.clean,
                    lower=args.lower
                )

            else:

                result = TextProcessor.clean(
                    args.clean,
                    lower=args.lower
                )

            print(result)

        elif args.tokenize:

            text = read_input(
                args.tokenize
            )

            tokens = TextProcessor.tokenize(
                text,
                mode="sentences"
                if args.sent
                else "words",
                remove_stop=args.stop,
                remove_punct=args.punct,
                stem=args.stem
            )

            print(tokens)

        elif args.postag:

            text = read_input(
                args.postag
            )

            result = (
                TextProcessor.pos_tag_text(
                    text
                )
            )

            print(result)

        elif args.normalize:

            text = read_input(
                args.normalize
            )

            result = (
                TextProcessor.normalize(
                    text,
                    stem=args.stem
                )
            )

            print(result)

        elif args.lexdiv:

            filepath = get_book_filepath(args.lexdiv)

            text = TextProcessor.clean_file(
                filepath,
                lower=True
            )

            result = LexicalDiversityAnalyzer.analyze(text, book_id=args.lexdiv)
            print(result)

        elif args.topics:

            filepath = get_book_filepath(args.topics)

            clean_text = TextProcessor.clean_file(
                filepath,
                lower=True
            )

            topics_dict = TopicModeler.analyze_topics(
                clean_text,
                book_id=args.topics
            )

            print(topics_dict)

        elif args.entities:

            filepath = get_book_filepath(args.entities)
            clean_text = TextProcessor.clean_file(filepath, lower=False)
            entities_dict = EntityExtractor.extract_entities(clean_text, book_id=args.entities)
            print(entities_dict)

        elif args.card:

            catalog = Catalog(CATALOG_PATH)
            book = catalog.get_book(args.card)
            filepath = get_book_filepath(args.card)

            clean_text = TextProcessor.clean_file(
                filepath,
                lower=True
            )

            lexdiv_result = LexicalDiversityAnalyzer.analyze(
                clean_text,
                book_id=args.card
            )

            topics_result = TopicModeler.analyze_topics(
                clean_text,
                book_id=args.card
            )

            entities_result = EntityExtractor.extract_entities(
                clean_text,
                book_id=args.card
            )

            summarize_result = Summarizer.summarize(
                clean_text,
                n_sentences=5,
                book_id=args.card
            )


            similar_result = SimilaritySearch.find_similar(
                args.card
            )

            card = BookCard(
                book=book,
                lexdiv=lexdiv_result,
                topics=topics_result,
                entities=entities_result,
                summary=summarize_result,
                similar=similar_result
            )

            print(card.to_dict())

        elif args.similar:

            result = SimilaritySearch.find_similar(
                args.similar
            )

            print(result)

        elif args.summarize:

            filepath = get_book_filepath(args.summarize)
            text = TextProcessor.clean_file(filepath, lower=False)

            print(Summarizer.summarize(
                text=text,
                n_sentences=5,
                book_id=args.summarize
            ))

    except BookwormError as e:

        print(
            f"Error: {e}",
            file=sys.stderr
        )

        sys.exit(1)


if __name__ == "__main__":
    main()