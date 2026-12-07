from pathlib import Path
from icrawler.builtin import BingImageCrawler

FISH_QUERIES = {
    "lele": "walking catfish clarias whole fish",
    "pari": "stingray whole fish",
    "kakap": "red snapper whole fish",
    "tongkol": "mackerel tuna euthynnus whole fish",
}

JUMLAH_PER_KELAS = 35


def main():
    base_dir = Path(__file__).resolve().parent / "dataset"

    for kelas, keyword in FISH_QUERIES.items():
        target_dir = base_dir / kelas
        target_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n=== Mengunduh {JUMLAH_PER_KELAS} gambar: {kelas} ({keyword}) ===")
        crawler = BingImageCrawler(
            downloader_threads=4,
            storage={"root_dir": str(target_dir)},
        )
        crawler.crawl(
            keyword=keyword,
            max_num=JUMLAH_PER_KELAS,
            file_idx_offset="auto",
        )

    print("\nSelesai! Cek folder dataset/lele, pari, kakap, dan tongkol.")


if __name__ == "__main__":
    main()