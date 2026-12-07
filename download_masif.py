import time
from pathlib import Path
import numpy as np
from PIL import Image
from icrawler.builtin import BingImageCrawler

MASSIVE_QUERIES = {
    "lele": [
        "ikan lele segar di pasar",
        "ikan lele utuh segar",
        "ikan lele dumbo segar",
        "jual ikan lele segar",
        "walking catfish clarias whole",
        "clarias gariepinus fresh fish",
        "catfish whole fresh market",
        "freshwater catfish whole body",
    ],
    "pari": [
        "ikan pari segar di pasar",
        "ikan pari utuh segar",
        "ikan pari kembang laut",
        "jual ikan pari segar",
        "stingray whole fish fresh",
        "stingray fish market",
        "blue spotted ribbontail ray",
        "dasyatis stingray whole",
    ],
    "kakap": [
        "ikan kakap merah segar di pasar",
        "ikan kakap merah utuh",
        "jual ikan kakap merah segar",
        "ikan bambangan kakap merah",
        "red snapper whole fish fresh",
        "red snapper fish market",
        "lutjanus malabaricus fish",
        "crimson snapper whole fish",
    ],
    "tongkol": [
        "ikan tongkol segar di pasar",
        "ikan tongkol utuh segar",
        "jual ikan tongkol segar",
        "ikan tongkol komo segar",
        "mackerel tuna whole fish",
        "kawakawa fish fresh market",
        "euthynnus affinis whole",
        "little tunny whole fish",
    ],
    "bukan_ikan": [
        "sayuran segar di pasar tradisional",
        "buah buahan segar di pasar",
        "daging ayam potong segar",
        "udang kepiting cumi pasar",
        "kucing anjing hewan darat",
        "wajah manusia portrait",
        "sepeda motor mobil jalan",
        "pemandangan gunung pohon rumah",
        "peralatan dapur piring gelas",
    ],
}

MAX_PER_QUERY = 35
MIN_SIZE = 150

def compute_dhash(img, hash_size=8):
    gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    pixels = np.asarray(gray, dtype=np.int16)
    diff = pixels[:, 1:] > pixels[:, :-1]
    return diff.flatten()

def is_near_duplicate(new_hash, existing_hashes, threshold=4):
    for h in existing_hashes:
        if np.count_nonzero(new_hash != h) <= threshold:
            return True
    return False

def clean_and_deduplicate(base_dir):
    print("\n=== Memfilter gambar rusak, terlalu kecil, & duplikat visual ===")
    for kelas in MASSIVE_QUERIES:
        cls_dir = base_dir / kelas
        if not cls_dir.exists():
            continue
        seen_hashes = []
        removed = 0
        valid = 0
        for f in sorted(cls_dir.iterdir()):
            if not f.is_file():
                continue
            try:
                with Image.open(f) as img:
                    w, h = img.size
                    if w < MIN_SIZE or h < MIN_SIZE:
                        raise ValueError("Resolusi terlalu kecil")
                    dhash = compute_dhash(img)
                if is_near_duplicate(dhash, seen_hashes, threshold=4):
                    f.unlink()
                    removed += 1
                else:
                    seen_hashes.append(dhash)
                    valid += 1
            except Exception:
                f.unlink(missing_ok=True)
                removed += 1
        print(f"- {kelas:<10}: {valid} foto unik siap pakai ({removed} duplikat/rusak/kecil dihapus)")

def main():
    base_dir = Path(__file__).resolve().parent / "dataset"
    total_queries = sum(len(q) for q in MASSIVE_QUERIES.values())
    step = 0

    for kelas, queries in MASSIVE_QUERIES.items():
        target_dir = base_dir / kelas
        target_dir.mkdir(parents=True, exist_ok=True)
        for kw in queries:
            step += 1
            print(f"\n[{step}/{total_queries}] Mengunduh '{kelas}' -> '{kw}'")
            crawler = BingImageCrawler(
                downloader_threads=4,
                storage={"root_dir": str(target_dir)},
            )
            crawler.crawl(keyword=kw, max_num=MAX_PER_QUERY, file_idx_offset="auto")
            time.sleep(1.2)

    clean_and_deduplicate(base_dir)
    print("\nSelesai! Silakan kurasi gambar yang tidak relevan di folder dataset/.")

if __name__ == "__main__":
    main()