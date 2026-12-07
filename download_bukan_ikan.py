import time
from pathlib import Path
from icrawler.builtin import BingImageCrawler

NON_FISH_QUERIES = [
    "cat dog animal photo",
    "car motorcycle street",
    "landscape mountain tree house",
]

def main():
    target_dir = Path(__file__).resolve().parent / "dataset" / "bukan_ikan"
    target_dir.mkdir(parents=True, exist_ok=True)
    for kw in NON_FISH_QUERIES:
        print(f"\n=== Mengunduh gambar bukan ikan: {kw} ===")
        crawler = BingImageCrawler(downloader_threads=4, storage={"root_dir": str(target_dir)})
        crawler.crawl(keyword=kw, max_num=10, file_idx_offset="auto")
        time.sleep(2)
    print("\nSelesai! Cek folder dataset/bukan_ikan dan hapus jika ada gambar ikan yang nyasar.")

if __name__ == "__main__":
    main()