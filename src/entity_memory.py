import json
from pathlib import Path

CACHE_DIR = Path(".bookworm_cache")
CACHE_DIR.mkdir(exist_ok=True)

MEMORY_FILE = CACHE_DIR / "entity_memory.json"


def load_memory() -> dict:
    if MEMORY_FILE.exists():
        return json.loads(MEMORY_FILE.read_text())

    return {}


def save_memory(memory: dict):
    MEMORY_FILE.write_text(
        json.dumps(
            memory,
            indent=2,
            ensure_ascii=False
        )
    )


def update_entity(memory, entity_name, label):
    memory.setdefault(entity_name, {})
    memory[entity_name][label] = (
        memory[entity_name].get(label, 0) + 1
    )


def get_best_label(memory, entity_name):
    stats = memory.get(entity_name)

    if not stats:
        return None

    total = sum(stats.values())

    if total < 5:
        return None

    return max(
        stats.items(),
        key=lambda x: x[1]
    )[0]