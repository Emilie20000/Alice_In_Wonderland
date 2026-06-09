from dataclasses import dataclass, field
from .book import Book


@dataclass
class BookCard:
    book: Book

    lexdiv: dict = field(default_factory=dict)
    topics: dict = field(default_factory=dict)
    entities: dict = field(default_factory=dict)

    summary: str = ""
    similar: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "info": {
                "id": str(self.book.id),
                "authors": self.book.authors,
                "bookshelves": self.book.bookshelves,
            },
            "lexdiv": self.lexdiv,
            "topics": self.topics,
            "entities": self.entities,
            "summary": self.summary,
            "similar": self.similar,
        }