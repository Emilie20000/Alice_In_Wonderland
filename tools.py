#!/usr/bin/env python3

import argparse
import csv
import sys
import os
import requests

CATALOG_PATH = "data/pg_catalog.csv"

IDX_ID = 0
IDX_TITLE = 3
IDX_AUTHOR = 5
IDX_BOOKSHELVES = 8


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
                if not row:
                    continue

                if len(row) <= IDX_ID:
                    continue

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

                    result = {
                        'id': row[IDX_ID],
                        'title': title,
                        'authors': author,
                        'bookshelves': shelves_str
                    }

                    print(result)
                    return result

            if not found:
                print(f"Error: Book ID {book_id} not found.", file=sys.stderr)
                sys.exit(1)

    except FileNotFoundError:
        print(f"Error: Catalog file '{csv_path}' not found.", file=sys.stderr)
        print("Please download 'gutenberg_catalog.csv' and place it in 'data/'.", file=sys.stderr)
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


def main():
    parser = argparse.ArgumentParser(prog='tools.py')

    op_group = parser.add_mutually_exclusive_group(required=True)
    op_group.add_argument('--info', metavar='ID', type=int, help="Afficher les informations d'un livre")
    op_group.add_argument('--download', metavar='ID', type=int, help="Télécharger le livre en format texte")

    args = parser.parse_args()

    if args.info:
        get_book_info(args.info)
    elif args.download:
        download_book(args.download)


if __name__ == "__main__":
    main()