import time
from pathlib import Path
from icrawler.builtin import BingImageCrawler

FISH_QUERIES = {
    "lele": "ikan lele",
    "kakap": "ikan kakap merah",
    "tongkol": "ikan tongkol",
}

def main():
    base_dir = Path(__file__).resolve().parent / "dataset"
    for kelas, keyword in FISH_QUERIES.items():
        target_dir = base_dir / kelas
        target_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n=== Mengunduh gambar: {kelas} ({keyword}) ===")
        crawler = BingImageCrawler(downloader_threads=4, storage={"root_dir": str(target_dir)})
        crawler.crawl(keyword=keyword, max_num=30, file_idx_offset="auto")
        time.sleep(2)
    print("\nSelesai! Cek folder dataset/lele, kakap, dan tongkol.")

if __name__ == "__main__":
    main()