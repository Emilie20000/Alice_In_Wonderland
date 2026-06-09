import json
from pathlib import Path

CACHE_DIR = Path(".bookworm_cache")
CACHE_DIR.mkdir(exist_ok=True)


def _path(operation: str, book_id: int) -> Path:
    book_dir = CACHE_DIR / str(book_id)
    book_dir.mkdir(parents=True, exist_ok=True)

    return book_dir / f"{operation}.json"


def load(operation: str, book_id: int):
    path = _path(operation, book_id)

    if path.exists():
        return json.loads(path.read_text())

    return None


def save(operation: str, book_id: int, data):
    path = _path(operation, book_id)

    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False)
    )