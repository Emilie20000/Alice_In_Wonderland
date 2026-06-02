import csv

from src.models.book import Book


class Catalog:

    def __init__(self, csv_path):
        self.csv_path = csv_path

    def get_book(self, book_id: int) -> Book:

        with open(self.csv_path, newline='', encoding='utf-8') as f:

            reader = csv.reader(f)

            next(reader)

            for row in reader:

                if not row:
                    continue

                try:
                    current_id = int(row[0])
                except ValueError:
                    continue

                if current_id == book_id:

                    shelves = "; ".join(
                        cat.strip()
                        for cat in row[8:]
                        if cat.strip()
                    )

                    return Book(
                        id=current_id,
                        title=row[3],
                        authors=row[5],
                        bookshelves=shelves
                    )

        raise ValueError(f"Book {book_id} not found")