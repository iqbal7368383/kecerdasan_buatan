import hashlib
import time
from pathlib import Path
from PIL import Image
from icrawler.builtin import BingImageCrawler

MULTI_QUERIES = {
    "lele": [
        "ikan lele segar di pasar",
        "ikan lele utuh segar",
        "walking catfish clarias whole fish",
        "clarias batrachus fresh fish",
    ],
    "pari": [
        "ikan pari segar di pasar",
        "ikan pari utuh",
        "stingray whole fish fresh",
        "blue spotted stingray whole",
    ],
    "kakap": [
        "ikan kakap merah segar di pasar",
        "ikan kakap merah utuh",
        "red snapper whole fish fresh",
        "lutjanus red snapper fish",
    ],
    "tongkol": [
        "ikan tongkol segar di pasar",
        "ikan tongkol utuh segar",
        "mackerel tuna whole fish",
        "euthynnus affinis fresh fish",
    ],
    "bukan_ikan": [
        "sayuran dan buah di pasar",
        "daging ayam potong segar",
        "kucing anjing hewan peliharaan",
        "wajah orang portrait",
        "motor mobil benda sehari hari",
    ],
}

MAX_PER_QUERY = 20

def clean_and_deduplicate(base_dir):
    print("\n=== Membersihkan file rusak & gambar duplikat ===")
    for kelas in MULTI_QUERIES:
        cls_dir = base_dir / kelas
        if not cls_dir.exists():
            continue
        seen_hashes = set()
        removed = 0
        valid = 0
        for f in sorted(cls_dir.iterdir()):
            if not f.is_file():
                continue
            try:
                with Image.open(f) as img:
                    img.verify()
                file_hash = hashlib.md5(f.read_bytes()).hexdigest()
                if file_hash in seen_hashes:
                    f.unlink()
                    removed += 1
                else:
                    seen_hashes.add(file_hash)
                    valid += 1
            except Exception:
                f.unlink(missing_ok=True)
                removed += 1
        print(f"- {kelas}: {valid} gambar valid siap pakai ({removed} duplikat/rusak dihapus)")

def main():
    base_dir = Path(__file__).resolve().parent / "dataset"
    for kelas, queries in MULTI_QUERIES.items():
        target_dir = base_dir / kelas
        target_dir.mkdir(parents=True, exist_ok=True)
        for kw in queries:
            print(f"\n>>> Mengunduh [{kelas}] dengan kata kunci: '{kw}'")
            crawler = BingImageCrawler(
                downloader_threads=4,
                storage={"root_dir": str(target_dir)},
            )
            crawler.crawl(keyword=kw, max_num=MAX_PER_QUERY, file_idx_offset="auto")
            time.sleep(1.5)

    clean_and_deduplicate(base_dir)
    print("\nSelesai! Buka folder dataset/ untuk menyortir gambar yang tidak relevan.")

if __name__ == "__main__":
    main()