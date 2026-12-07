import time
from pathlib import Path
from icrawler.builtin import BingImageCrawler

QUERIES = [
    "website dashboard screenshot white background",
    "microsoft word excel document page",
    "smartphone laptop product white background",
]

def main():
    target_dir = Path(__file__).resolve().parent / "dataset" / "bukan_ikan"
    for kw in QUERIES:
        print(f"\n>>> Mengunduh [{kw}] ke bukan_ikan...")
        crawler = BingImageCrawler(downloader_threads=4, storage={"root_dir": str(target_dir)})
        crawler.crawl(keyword=kw, max_num=12, file_idx_offset="auto")
        time.sleep(1.2)
    total = len(list(target_dir.glob("*.*")))
    print(f"\nSelesai! Total file di dataset/bukan_ikan sekarang: {total} gambar.")

if __name__ == "__main__":
    main()