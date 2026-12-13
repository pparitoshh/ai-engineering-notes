"""OCR-cache all acceptance images (book scans + handwritten pages) once."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from lib import adapters

BOOK = sorted(Path("/home/paritosh/.hermes/cache/documents/native-inputs").glob(
    "**/img_*.jpg"))
# separate the two material sets by directory hash (they live in distinct dirs)
BOOK_DIRS = {
    "1c07e06f0961a80850d41c820b61cfb1987dc104d88e7a7056f7d95f8dcd9030",
    "85a86af46ecbe15e2456fb21e7014445446a4f605344bb4ca7edd4cd67efbe5c",
    "27da160f1d384e0bacb9b17ffa024c513a05728b4b00e677321c97bbe204f582",
    "f7855527ea0d4517e66325972b276bd3013f1d78f65818dd912709b0c680d591",
    "c5af216505ef382b89a89b01af56886de851d7280be54247e6bbe99a613f31d0",
    "6160a75e65c5ef40137068e033e23b98386d79d8493d591053f7a09d90824886",
    "5240876fd1fc6c108a7706705a36c5692cb03583eb8743895afec2fcd2655b00",
    "a07f0a99916faa3b7a6b9c9588ea0ff3eb28af077c32f7100d0eb3d8e113bf21",
    "d2f99fd3553b4745cfdda26fe013ccd91c5aed66bb853b4d3a530c890bbc8114",
    "6cacb0d0aaee0a5fd60ae9ac953e069b6fe0ccea709696e9515f47887e964189",
}
USER_DIRS = {
    "22485ef5cd85351ab34dcf184e560ce777c500021cbf3037d11c4e7982d85a6b",
    "d756ac4943471cf7314c265467755727275b037d93340f3c6c37bfe40ed2ec81",
    "c09908aea4ec3a773852371c7c31a60188cad9ec8e5baeef4cc085cf2ffdb207",
    "51ae5bdec9a8d5b5ecc39dcae850184bfbf39697d3628d1395b87b26f275c499",
    "5b38fb9da5e02740e45285fdbf62db46a068e384eb27c669d60ba402b11ed634",
    "fa1ddd5e8aed4a573101de59ff602dddf350f05163247c357600098b56e596f4",
}

book_imgs, user_imgs = [], []
for p in BOOK:
    d = p.parent.name
    if d in BOOK_DIRS:
        book_imgs.append(str(p))
    elif d in USER_DIRS:
        user_imgs.append(str(p))

print(f"book={len(book_imgs)} user={len(user_imgs)}", flush=True)
n = [0]

def cb(tag):
    def f(i, total, cached):
        n[0] += 1
        print(f"[{tag}] {i + 1}/{total}" + (" cached" if cached else ""), flush=True)
    return f

b = adapters.ocr_images(book_imgs, "PSDS", "", cache_dir=Path("state/ingest/book-ocr"), on_page=cb("book"))
u = adapters.ocr_images(user_imgs, "notes", "", cache_dir=Path("state/ingest/user-notes-ocr"), on_page=cb("user"))
print(f"DONE ocr: book chunks={len(b)} user chunks={len(u)} pages={n[0]}", flush=True)
