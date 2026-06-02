#!/usr/bin/env python3

import argparse
import csv
import sys
import os
import requests
import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk import pos_tag, word_tokenize

CATALOG_PATH = "../data/pg_catalog.csv"
IDX_ID = 0
IDX_TITLE = 3
IDX_AUTHOR = 5
IDX_BOOKSHELVES = 8

try:
    STOPWORDS = set(stopwords.words('english'))
    nltk.download('punkt', quiet=True)
    nltk.download('averaged_perceptron_tagger', quiet=True)
    nltk.download('wordnet', quiet=True)
    nltk.download('omw-1.4', quiet=True)
except LookupError:
    print("Downloading NLTK data...", file=sys.stderr)
    nltk.download('stopwords', quiet=True)
    nltk.download('punkt', quiet=True)
    nltk.download('averaged_perceptron_tagger', quiet=True)
    nltk.download('wordnet', quiet=True)
    nltk.download('omw-1.4', quiet=True)
    STOPWORDS = set(stopwords.words('english'))

stemmer = PorterStemmer()


def get_book_info(book_id, csv_path=CATALOG_PATH):
    try:
        with open(csv_path, newline='', encoding='utf-8') as f:
            reader = csv.reader(f)
            try:
                next(reader)
            except StopIteration:
                print("Error: CSV file is empty.", file=sys.stderr)
                sys.exit(1)
            found = False
            for row in reader:
                if not row or len(row) <= IDX_ID: continue
                try:
                    row_id = int(row[IDX_ID])
                except ValueError:
                    continue
                if row_id == book_id:
                    found = True
                    title = row[IDX_TITLE] if len(row) > IDX_TITLE else ""
                    author = row[IDX_AUTHOR] if len(row) > IDX_AUTHOR else ""
                    if len(row) > IDX_BOOKSHELVES:
                        raw_categories = row[IDX_BOOKSHELVES:]
                        clean_categories = [cat.strip() for cat in raw_categories if cat.strip()]
                        shelves_str = "; ".join(clean_categories)
                    else:
                        shelves_str = ""
                    result = {'id': row[IDX_ID], 'title': title, 'authors': author, 'bookshelves': shelves_str}
                    print(result)
                    return result
            if not found:
                print(f"Error: Book ID {book_id} not found.", file=sys.stderr)
                sys.exit(1)
    except FileNotFoundError:
        print(f"Error: Catalog file '{csv_path}' not found.", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Error reading catalog: {e}", file=sys.stderr)
        sys.exit(1)


def download_book(book_id, output_dir="books"):
    os.makedirs(output_dir, exist_ok=True)
    url = f"https://www.gutenberg.org/ebooks/{book_id}.txt.utf-8"
    filepath = os.path.join(output_dir, f"{book_id}.txt")
    try:
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(response.text)
        print(f"Book downloaded successfully: {filepath}")
    except requests.exceptions.HTTPError as e:
        if e.response.status_code == 404:
            print(f"Error: Book ID {book_id} not found on Gutenberg.", file=sys.stderr)
        else:
            print(f"Error: HTTP {e.response.status_code} - {e}", file=sys.stderr)
        sys.exit(1)
    except requests.exceptions.Timeout:
        print(f"Error: Request timed out for Book ID {book_id}.", file=sys.stderr)
        sys.exit(1)
    except requests.exceptions.RequestException as e:
        print(f"Error: Network error - {e}", file=sys.stderr)
        sys.exit(1)
    except IOError as e:
        print(f"Error: Could not save file '{filepath}' - {e}", file=sys.stderr)
        sys.exit(1)


def clean_text(text: str, lower: bool = False) -> str:
    cleaned = text
    start_marker = "*** START OF THE PROJECT GUTENBERG"
    if start_marker in cleaned:
        start_pos = cleaned.find(start_marker)
        cleaned = cleaned[start_pos + len(start_marker):]
        next_newline = cleaned.find('\n')
        if next_newline != -1:
            cleaned = cleaned[next_newline + 1:]
        else:
            cleaned = cleaned.lstrip()
    end_marker = "*** END OF THE PROJECT GUTENBERG"
    if end_marker in cleaned:
        end_pos = cleaned.find(end_marker)
        cleaned = cleaned[:end_pos]
    cleaned = re.sub(r'\s+', ' ', cleaned)
    if lower:
        cleaned = cleaned.lower()
    return cleaned.strip()


def clean_file(file_path: str, lower: bool = False) -> str:
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        return clean_text(content, lower)
    except FileNotFoundError:
        print(f"Error: File '{file_path}' not found.", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Error reading file: {e}", file=sys.stderr)
        sys.exit(1)


def tokenize_text(text: str, mode='words', remove_stop=False, remove_punct=False, do_stem=False) -> list:

    tokens = []

    text = text.replace('\n', ' ').replace('\r', ' ')

    if mode == 'sentences':
        raw_tokens = re.split(r'(?<=[.!?])\s+', text)
        tokens = [t.strip() for t in raw_tokens if t.strip()]
    else:
        temp_text = re.sub(r'[^\w\s]', ' ', text)
        tokens = temp_text.split()
        tokens = [t for t in tokens if t]

    if remove_punct:
        tokens = [t for t in tokens if not all(char in string.punctuation for char in t)]

    if remove_stop:
        tokens = [t for t in tokens if t.lower() not in STOPWORDS]

    tokens = [t.lower() for t in tokens]

    if do_stem:
        tokens = [stemmer.stem(t) for t in tokens]

    return tokens


def postag_text(tokens_string: str) -> list:
    tokens_list = re.findall(r'\w+[^\w\s]*|[^\w\s]+', tokens_string)
    tokens_list = [t for t in tokens_list if t]
    tagged_tokens = pos_tag(tokens_list)
    return tagged_tokens


def normalize_text(text: str, use_stem=False) -> list:
    tokens = word_tokenize(text)

    if use_stem:
        stemmer = PorterStemmer()
        return [stemmer.stem(token).lower() for token in tokens]

    else:
        lemmatizer = WordNetLemmatizer()
        tagged = pos_tag(tokens)

        normalized_tokens = []
        for word, tag in tagged:
            pos_map = {
                'N': 'n', 'V': 'v', 'J': 'a', 'R': 'r'
            }

            nltk_pos = tag[0].upper()
            wordnet_pos = pos_map.get(nltk_pos, 'n')

            lemma = lemmatizer.lemmatize(word, pos=wordnet_pos)
            normalized_tokens.append(lemma)

        return normalized_tokens


def main():
    parser = argparse.ArgumentParser(prog='tools.py')

    op_group = parser.add_mutually_exclusive_group(required=True)
    op_group.add_argument('--info', metavar='ID', type=int, help="Afficher les informations d'un livre")
    op_group.add_argument('--download', metavar='ID', type=int, help="Télécharger le livre en format texte")
    op_group.add_argument('--clean', metavar='TEXT', type=str, help="Nettoyer un texte (ou chemin de fichier)")
    op_group.add_argument('--tokenize', metavar='TEXT', type=str, help="Découper un texte en tokens")
    op_group.add_argument('--postag', metavar='TOKENS', type=str,help="Assigner des tags à une liste de tokens")
    op_group.add_argument('--normalize', metavar='TOKENS', type=str, help="Normaliser une liste de tokens")

    parser.add_argument('--lower', action='store_true', help="Convertir le texte nettoyé en minuscules")
    parser.add_argument('--sent', action='store_true', help="Tokeniser par phrases")
    parser.add_argument('--stop', action='store_true', help="Supprimer les stopwords")
    parser.add_argument('--punct', action='store_true', help="Supprimer la ponctuation")
    parser.add_argument('--stem', action='store_true', help="Appliquer le stemming")

    args = parser.parse_args()

    if args.info:
        get_book_info(args.info)
    elif args.download:
        download_book(args.download)
    elif args.clean:
        if os.path.isfile(args.clean):
            result = clean_file(args.clean, args.lower)
        else:
            result = clean_text(args.clean, args.lower)
        print(result)
    elif args.tokenize:
        text_to_process = args.tokenize
        if os.path.isfile(args.tokenize):
            with open(args.tokenize, 'r', encoding='utf-8') as f:
                text_to_process = f.read()

        tokens = tokenize_text(
            text_to_process,
            mode='sentences' if args.sent else 'words',
            remove_stop=args.stop,
            remove_punct=args.punct,
            do_stem=args.stem
        )
        print(tokens)

    elif args.postag:
        tokens_string = args.postag
        if os.path.isfile(args.postag):
            with open(args.postag, 'r', encoding='utf-8') as f:
                tokens_string = f.read().strip()

        result = postag_text(tokens_string)
        print(result)

    elif args.normalize:
        text_to_process = args.normalize
        if os.path.isfile(args.normalize):
            with open(args.normalize, 'r', encoding='utf-8') as f:
                text_to_process = f.read()

        result = normalize_text(text_to_process, use_stem=args.stem)
        print(result)


if __name__ == "__main__":
    main()