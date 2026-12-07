import time
from pathlib import Path
from icrawler.builtin import BingImageCrawler

EXTRA_QUERIES = [
    "computer screen desktop interface screenshot",
    "paper document text page",
    "indoor room desk chair laptop",
]

def main():
    target_dir = Path(__file__).resolve().parent / "dataset" / "bukan_ikan"
    target_dir.mkdir(parents=True, exist_ok=True)
    for kw in EXTRA_QUERIES:
        print(f"\n>>> Menambah variasi bukan_ikan: '{kw}'")
        crawler = BingImageCrawler(downloader_threads=4, storage={"root_dir": str(target_dir)})
        crawler.crawl(keyword=kw, max_num=10, file_idx_offset="auto")
        time.sleep(1.5)
    print("\nSelesai! Variasi bukan_ikan berhasil ditambahkan.")

if __name__ == "__main__":
    main()