from dataclasses import dataclass

@dataclass
class Book:
    id: int
    title: str = ""
    authors: str = ""
    bookshelves: str = ""

    raw_text: str | None = None
    clean_text: str | None = None