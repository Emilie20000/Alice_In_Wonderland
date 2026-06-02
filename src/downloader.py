import os
import requests


class Downloader:

    BASE_URL = "https://www.gutenberg.org/ebooks"

    @classmethod
    def download(cls, book_id: int, output_dir="books"):

        os.makedirs(output_dir, exist_ok=True)

        url = f"{cls.BASE_URL}/{book_id}.txt.utf-8"

        response = requests.get(url, timeout=30)

        response.raise_for_status()

        path = os.path.join(output_dir, f"{book_id}.txt")

        with open(path, "w", encoding="utf-8") as f:
            f.write(response.text)

        return path