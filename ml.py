from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
import threading

import joblib
import matplotlib
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps
from scipy import ndimage
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer
from sklearn.tree import DecisionTreeClassifier

# Backend non-GUI agar aman dijalankan di server Flask
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CLASSES = ["lele", "pari", "kakap", "tongkol", "bukan_ikan"]

CLASS_LABELS = {
    "lele": "Ikan Lele",
    "pari": "Ikan Pari",
    "kakap": "Ikan Kakap",
    "tongkol": "Ikan Tongkol",
    "bukan_ikan": "Bukan Ikan",
}

ALLOWED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

_ORT_LOCK = threading.Lock()
_ORT_SESSION = None
_ORT_INPUT_NAME = None


def _get_embed_session(base_dir=None):
    """Memuat model ONNX MobileNetV2 sekali saja secara thread-safe."""
    global _ORT_SESSION, _ORT_INPUT_NAME
    if _ORT_SESSION is not None:
        return _ORT_SESSION, _ORT_INPUT_NAME

    with _ORT_LOCK:
        if _ORT_SESSION is not None:
            return _ORT_SESSION, _ORT_INPUT_NAME
        root = Path(base_dir) if base_dir else Path(__file__).resolve().parent
        onnx_path = root / "models" / "mobilenetv2_embed.onnx"
        if not onnx_path.exists():
            raise FileNotFoundError(
                f"File ekstraktor fitur tidak ditemukan: {onnx_path}"
            )
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        _ORT_SESSION = ort.InferenceSession(
            str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        _ORT_INPUT_NAME = _ORT_SESSION.get_inputs()[0].name
        return _ORT_SESSION, _ORT_INPUT_NAME


def _rgb_to_lab(rgb):
    """Konversi sRGB [0,1] ke ruang warna perseptual CIE Lab ternormalisasi [0,1]."""
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
    y = (0.2126729 * r + 0.7151522 * g + 0.0721750 * b) / 1.00000
    z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883

    f = lambda t: np.where(t > 0.008856, np.cbrt(t), 7.787 * t + 16.0 / 116.0)
    fx, fy, fz = f(x), f(y), f(z)
    l_ch = (116.0 * fy - 16.0) / 100.0
    a_ch = (500.0 * (fx - fy) + 75.0) / 150.0
    b_ch = (200.0 * (fy - fz) + 75.0) / 150.0
    return np.stack(
        [np.clip(l_ch, 0.0, 1.0), np.clip(a_ch, 0.0, 1.0), np.clip(b_ch, 0.0, 1.0)],
        axis=-1,
    )


def _normalize_lighting(im_pil):
    """Menyeimbangkan warna (mild Gray-World) dan pencahayaan gelap/silau."""
    arr = np.asarray(im_pil, dtype=np.float32) / 255.0
    means = arr.mean(axis=(0, 1)) + 1e-5
    gains = np.clip(means.mean() / means, 0.78, 1.28)
    arr = np.clip(arr * (0.75 + 0.25 * gains), 0.0, 1.0)

    lum = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    mean_lum = float(lum.mean())
    if mean_lum < 0.32:
        arr = np.clip(arr ** 0.75, 0.0, 1.0)
        lum = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    elif mean_lum > 0.78:
        arr = np.clip(arr ** 1.20, 0.0, 1.0)
        lum = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]

    p2, p98 = np.percentile(lum, [2, 98])
    if p98 - p2 > 0.08:
        stretched = np.clip((lum - p2) / (p98 - p2), 0.0, 1.0)
        scale = (0.55 * lum + 0.45 * stretched) / (lum + 1e-4)
        arr = np.clip(arr * scale[..., None], 0.0, 1.0)

    return Image.fromarray((arr * 255).astype(np.uint8)), arr


def _segment_foreground(arr_small):
    """Mendeteksi area objek utama vs latar belakang pekat/seragam di ruang CIE Lab."""
    h, w = arr_small.shape[:2]
    lab = _rgb_to_lab(arr_small)
    rim = max(6, int(min(h, w) * 0.10))
    border_mask = np.zeros((h, w), dtype=bool)
    border_mask[:rim, :] = True
    border_mask[-rim:, :] = True
    border_mask[:, :rim] = True
    border_mask[:, -rim:] = True

    feat = np.stack(
        [lab[..., 0] * 0.65, lab[..., 1] * 1.4, lab[..., 2] * 1.4], axis=-1
    )
    border_px = feat[border_mask]

    rng = np.random.default_rng(7)
    idx = rng.choice(len(border_px), size=min(4, len(border_px)), replace=False)
    centers = border_px[idx].copy()
    for _ in range(4):
        dists = np.linalg.norm(border_px[:, None, :] - centers[None, :, :], axis=2)
        labels = np.argmin(dists, axis=1)
        for k_i in range(len(centers)):
            pts = border_px[labels == k_i]
            if len(pts) > 0:
                centers[k_i] = np.median(pts, axis=0)

    d_bg = np.min(
        np.linalg.norm(feat[:, :, None, :] - centers[None, None, :, :], axis=3),
        axis=2,
    )
    yy, xx = np.mgrid[0:h, 0:w]
    r2 = ((yy - h / 2.0) / (h / 2.0)) ** 2 + ((xx - w / 2.0) / (w / 2.0)) ** 2
    thresh = max(0.11, min(0.30, float(np.percentile(d_bg[border_mask], 85)) * 1.25))

    fg = (d_bg > thresh) & (r2 <= 0.92)
    fg = ndimage.binary_closing(fg, iterations=2)
    fg = ndimage.binary_fill_holes(fg)

    cov = float(fg.mean())
    bbox = None
    if 0.08 <= cov <= 0.72:
        ys, xs = np.where(fg)
        pad_y, pad_x = int(0.06 * h), int(0.06 * w)
        y0, y1 = max(0, int(ys.min()) - pad_y), min(h, int(ys.max()) + pad_y)
        x0, x1 = max(0, int(xs.min()) - pad_x), min(w, int(xs.max()) + pad_x)
        if (y1 - y0) > h * 0.25 and (x1 - x0) > w * 0.25:
            bbox = (x0 / w, y0 / h, x1 / w, y1 / h)

    labeled, n_comp = ndimage.label(fg)
    comp_boxes = []
    if n_comp > 0:
        sizes = np.bincount(labeled.ravel())[1:]
        order = np.argsort(sizes)[::-1]
        for cid_idx in order:
            if sizes[cid_idx] < int(0.06 * h * w):
                continue
            c_ys, c_xs = np.where(labeled == (cid_idx + 1))
            cy0, cy1 = max(0, int(c_ys.min()) - 4), min(h, int(c_ys.max()) + 4)
            cx0, cx1 = max(0, int(c_xs.min()) - 4), min(w, int(c_xs.max()) + 4)
            if (cy1 - cy0) >= int(0.18 * h) and (cx1 - cx0) >= int(0.18 * w):
                comp_boxes.append((cx0 / w, cy0 / h, cx1 / w, cy1 / h))
            if len(comp_boxes) >= 4:
                break

    return bbox, cov, comp_boxes


def _to_onnx_tensor(im_pil):
    im_r = im_pil.resize((224, 224), Image.Resampling.BILINEAR)
    x = np.asarray(im_r, dtype=np.float32) / 255.0
    x = (x - _IMAGENET_MEAN) / _IMAGENET_STD
    return np.transpose(x, (2, 0, 1)).astype(np.float32)


def _l2_normalize(vec):
    norm = np.linalg.norm(vec, axis=-1, keepdims=True) + 1e-8
    return vec / norm


def _prepare_image_views(image_source, crop_box=None):
    """Membuka gambar, menerapkan optional crop, normalisasi cahaya, dan membuat view full + crop."""
    if isinstance(image_source, Image.Image):
        orig_img = image_source.convert("RGB")
    else:
        with Image.open(image_source) as im:
            orig_img = ImageOps.exif_transpose(im).convert("RGB")

    orig_w, orig_h = orig_img.size

    if crop_box is not None:
        x1, y1, x2, y2 = crop_box
        cx1 = max(0, min(orig_w - 2, int(round(x1 * orig_w))))
        cy1 = max(0, min(orig_h - 2, int(round(y1 * orig_h))))
        cx2 = max(cx1 + 2, min(orig_w, int(round(x2 * orig_w))))
        cy2 = max(cy1 + 2, min(orig_h, int(round(y2 * orig_h))))
        orig_img = orig_img.crop((cx1, cy1, cx2, cy2))
        orig_w, orig_h = orig_img.size

    work = orig_img.copy()
    work.thumbnail((256, 256), Image.Resampling.BILINEAR)
    norm_im, norm_arr = _normalize_lighting(work)

    small_arr = (
        np.asarray(norm_im.resize((128, 128), Image.Resampling.BILINEAR), dtype=np.float32)
        / 255.0
    )
    fg_bbox, fg_cov, comp_boxes = _segment_foreground(small_arr)

    full_tensor = _to_onnx_tensor(norm_im)
    crop_tensor = None
    if fg_bbox is not None:
        nw, nh = norm_im.size
        crop_im = norm_im.crop(
            (
                int(fg_bbox[0] * nw),
                int(fg_bbox[1] * nh),
                int(fg_bbox[2] * nw),
                int(fg_bbox[3] * nh),
            )
        )
        crop_tensor = _to_onnx_tensor(crop_im)

    # Ringkasan visual untuk ditampilkan di antarmuka
    raw_small = np.asarray(work, dtype=np.float32) / 255.0
    rgb_mean = raw_small.mean(axis=(0, 1))
    gray = norm_arr.mean(axis=2)
    gx = np.abs(np.diff(gray, axis=1))
    gy = np.abs(np.diff(gray, axis=0))
    edge_density = float((np.mean(gx > 0.08) + np.mean(gy > 0.08)) / 2.0)

    raw_bright = float(raw_small.mean() * 100.0)
    if raw_bright < 32.0:
        light_note = "Redup (dinormalkan)"
    elif raw_bright > 78.0:
        light_note = "Sangat terang (dinormalkan)"
    else:
        light_note = "Cukup seimbang"

    summary = {
        "dimensi_asli": f"{orig_w} x {orig_h} px",
        "rasio_aspek": round(orig_w / max(orig_h, 1), 2),
        "rata_rata_rgb": [
            int(round(float(rgb_mean[0]) * 255)),
            int(round(float(rgb_mean[1]) * 255)),
            int(round(float(rgb_mean[2]) * 255)),
        ],
        "kecerahan_persen": round(raw_bright, 1),
        "kepadatan_tepi_persen": round(edge_density * 100.0, 1),
        "jumlah_fitur": 1280,
        "kondisi_cahaya": light_note,
        "latar_terisolasi": fg_bbox is not None,
        "cakupan_objek_persen": round(fg_cov * 100.0, 1),
        "jumlah_kandidat_objek": len(comp_boxes),
    }

    return norm_im, full_tensor, crop_tensor, comp_boxes, fg_cov, summary


def extract_features(image_source, base_dir=None, crop_box=None, use_tta=False):
    """Mengekstrak vektor fitur 1280 dimensi tahan cahaya & latar belakang."""
    sess, in_name = _get_embed_session(base_dir)
    norm_im, full_tensor, crop_tensor, _, _, summary = _prepare_image_views(
        image_source, crop_box=crop_box
    )

    batch = [full_tensor]
    has_crop = crop_tensor is not None
    if has_crop:
        batch.append(crop_tensor)
    if use_tta:
        batch.append(_to_onnx_tensor(ImageOps.mirror(norm_im)))

    embs = sess.run(None, {in_name: np.stack(batch, axis=0)})[0]
    embs = _l2_normalize(embs)

    if use_tta:
        full_emb = _l2_normalize(0.65 * embs[0] + 0.35 * embs[-1])
    else:
        full_emb = embs[0]

    if has_crop:
        vec = _l2_normalize(0.60 * full_emb + 0.40 * embs[1])
    else:
        vec = full_emb

    return vec.astype(np.float32), summary


class FishClassifier:
    def __init__(self, base_dir=None):
        self.base_dir = Path(base_dir) if base_dir else Path(__file__).resolve().parent
        self.dataset_dir = self.base_dir / "dataset"
        self.model_dir = self.base_dir / "models"
        self.static_dir = self.base_dir / "static"
        self.model_path = self.model_dir / "fish_models.pkl"
        self.cache_path = self.model_dir / "feature_cache.npz"
        self.chart_path = self.static_dir / "evaluasi.png"

        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.static_dir.mkdir(parents=True, exist_ok=True)
        for cls in CLASSES:
            (self.dataset_dir / cls).mkdir(parents=True, exist_ok=True)

        self.dt_model = None
        self.knn_model = None
        self.metadata = None
        self._load_saved_model()

    def _load_saved_model(self):
        if self.model_path.exists():
            try:
                bundle = joblib.load(self.model_path)
                self.dt_model = bundle.get("dt_model")
                self.knn_model = bundle.get("knn_model")
                self.metadata = bundle.get("metadata")
            except Exception:
                self.dt_model = None
                self.knn_model = None
                self.metadata = None

    def get_dataset_counts(self):
        counts = {}
        for cls in CLASSES:
            cls_dir = self.dataset_dir / cls
            if not cls_dir.exists():
                counts[cls] = 0
                continue
            files = [
                f
                for f in cls_dir.iterdir()
                if f.is_file() and f.suffix.lower() in ALLOWED_EXTS
            ]
            counts[cls] = len(files)
        return counts

    def get_status(self):
        counts = self.get_dataset_counts()
        return {
            "classes": CLASSES,
            "class_labels": CLASS_LABELS,
            "dataset_counts": counts,
            "total_images": sum(counts.values()),
            "is_trained": self.dt_model is not None and self.knn_model is not None,
            "has_chart": self.chart_path.exists(),
            "metadata": self.metadata,
        }

    def _load_cache(self):
        if not self.cache_path.exists():
            return {}
        try:
            data = np.load(self.cache_path, allow_pickle=False)
            keys = data["keys"]
            sigs = data["sigs"]
            vecs = data["vecs"]
            return {
                str(k): (str(s), vecs[i]) for i, (k, s) in enumerate(zip(keys, sigs))
            }
        except Exception:
            return {}

    def _save_cache(self, cache_dict):
        if not cache_dict:
            return
        keys = np.array(list(cache_dict.keys()))
        sigs = np.array([cache_dict[k][0] for k in keys])
        vecs = np.stack([cache_dict[k][1] for k in keys], axis=0).astype(np.float32)
        np.savez_compressed(self.cache_path, keys=keys, sigs=sigs, vecs=vecs)

    def _load_dataset(self):
        sess, in_name = _get_embed_session(self.base_dir)
        cache = self._load_cache()
        new_cache = {}
        skipped = 0
        valid_per_class = {cls: 0 for cls in CLASSES}

        all_items = []
        for cls in CLASSES:
            cls_dir = self.dataset_dir / cls
            if not cls_dir.exists():
                continue
            for file_path in sorted(cls_dir.iterdir()):
                if file_path.is_file() and file_path.suffix.lower() in ALLOWED_EXTS:
                    rel_key = f"{cls}/{file_path.name}"
                    st = file_path.stat()
                    sig = f"{st.st_size}:{st.st_mtime_ns}"
                    all_items.append((cls, file_path, rel_key, sig))

        results = {}
        to_compute = []
        for cls, file_path, rel_key, sig in all_items:
            cached = cache.get(rel_key)
            if cached is not None and cached[0] == sig:
                results[rel_key] = cached[1]
                new_cache[rel_key] = cached
            else:
                to_compute.append((cls, file_path, rel_key, sig))

        if to_compute:
            def _prep(item):
                cls, fp, rkey, sig = item
                try:
                    _, ft, ct, _, _, _ = _prepare_image_views(fp)
                    return (rkey, sig, ft, ct, None)
                except Exception as exc:
                    return (rkey, sig, None, None, exc)

            with ThreadPoolExecutor(max_workers=6) as pool:
                prepped = list(pool.map(_prep, to_compute))

            valid_preps = [p for p in prepped if p[4] is None]
            for p in prepped:
                if p[4] is not None:
                    skipped += 1

            if valid_preps:
                full_arr = np.stack([p[2] for p in valid_preps], axis=0)
                emb_full = _l2_normalize(
                    np.concatenate(
                        [
                            sess.run(None, {in_name: full_arr[i : i + 32]})[0]
                            for i in range(0, len(full_arr), 32)
                        ],
                        axis=0,
                    )
                )

                crop_indices = [i for i, p in enumerate(valid_preps) if p[3] is not None]
                emb_crop_map = {}
                if crop_indices:
                    crop_arr = np.stack([valid_preps[i][3] for i in crop_indices], axis=0)
                    emb_crops = _l2_normalize(
                        np.concatenate(
                            [
                                sess.run(None, {in_name: crop_arr[i : i + 32]})[0]
                                for i in range(0, len(crop_arr), 32)
                            ],
                            axis=0,
                        )
                    )
                    for idx, vec_c in zip(crop_indices, emb_crops):
                        emb_crop_map[idx] = vec_c

                for i, (rkey, sig, _, _, _) in enumerate(valid_preps):
                    if i in emb_crop_map:
                        vec = _l2_normalize(0.60 * emb_full[i] + 0.40 * emb_crop_map[i])
                    else:
                        vec = emb_full[i]
                    vec = vec.astype(np.float32)
                    results[rkey] = vec
                    new_cache[rkey] = (sig, vec)

            self._save_cache(new_cache)

        X, y = [], []
        for cls, _, rel_key, _ in all_items:
            if rel_key in results:
                X.append(results[rel_key])
                y.append(cls)
                valid_per_class[cls] += 1

        return np.array(X, dtype=np.float32), np.array(y), skipped, valid_per_class

    def _evaluate_model(self, model, X_test, y_test):
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
        rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
        f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
        cm = confusion_matrix(y_test, y_pred, labels=CLASSES)
        report_dict = classification_report(
            y_test, y_pred, labels=CLASSES, output_dict=True, zero_division=0
        )

        per_class = []
        for cls in CLASSES:
            c_info = report_dict.get(cls, {})
            per_class.append(
                {
                    "class": cls,
                    "label": CLASS_LABELS[cls],
                    "precision": round(float(c_info.get("precision", 0.0)) * 100, 2),
                    "recall": round(float(c_info.get("recall", 0.0)) * 100, 2),
                    "f1_score": round(float(c_info.get("f1-score", 0.0)) * 100, 2),
                    "support": int(c_info.get("support", 0)),
                }
            )

        return {
            "accuracy": round(float(acc) * 100, 2),
            "precision": round(float(prec) * 100, 2),
            "recall": round(float(rec) * 100, 2),
            "f1_score": round(float(f1) * 100, 2),
            "confusion_matrix": cm.tolist(),
            "per_class": per_class,
        }

    def _generate_evaluation_chart(self, dt_eval, knn_eval, k_used, max_depth):
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
        fig.patch.set_facecolor("#ffffff")

        metrics_names = ["Akurasi", "Precision", "Recall", "F1-Score"]
        dt_vals = [
            dt_eval["accuracy"],
            dt_eval["precision"],
            dt_eval["recall"],
            dt_eval["f1_score"],
        ]
        knn_vals = [
            knn_eval["accuracy"],
            knn_eval["precision"],
            knn_eval["recall"],
            knn_eval["f1_score"],
        ]

        x = np.arange(len(metrics_names))
        width = 0.35

        bars1 = axes[0].bar(
            x - width / 2, dt_vals, width, label="Decision Tree", color="#2563eb"
        )
        bars2 = axes[0].bar(
            x + width / 2, knn_vals, width, label=f"KNN (k={k_used})", color="#0d9488"
        )
        axes[0].set_ylim(0, 112)
        axes[0].set_ylabel("Skor (%)")
        axes[0].set_title("Perbandingan Performa Model")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(metrics_names)
        axes[0].legend(loc="lower right")
        axes[0].grid(axis="y", linestyle="--", alpha=0.4)

        for bars in (bars1, bars2):
            for bar in bars:
                h = bar.get_height()
                axes[0].annotate(
                    f"{h:.1f}%",
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )

        labels_short = [c.replace("_", " ").capitalize() for c in CLASSES]
        cm_configs = [
            (
                axes[1],
                np.array(dt_eval["confusion_matrix"]),
                f"Confusion Matrix - Decision Tree\n(max_depth={max_depth if max_depth else '8'})",
                "Blues",
            ),
            (
                axes[2],
                np.array(knn_eval["confusion_matrix"]),
                f"Confusion Matrix - KNN\n(k={k_used})",
                "Greens",
            ),
        ]

        for ax, cm, title, cmap in cm_configs:
            ax.imshow(cm, interpolation="nearest", cmap=cmap)
            ax.set_title(title, fontsize=10)
            ax.set_xticks(np.arange(len(labels_short)))
            ax.set_yticks(np.arange(len(labels_short)))
            ax.set_xticklabels(labels_short, rotation=25)
            ax.set_yticklabels(labels_short)
            ax.set_xlabel("Prediksi")
            ax.set_ylabel("Aktual")

            thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
            for i in range(cm.shape[0]):
                for j in range(cm.shape[1]):
                    ax.text(
                        j,
                        i,
                        str(cm[i, j]),
                        ha="center",
                        va="center",
                        color="white" if cm[i, j] > thresh else "black",
                        fontweight="bold",
                    )

        plt.tight_layout()
        plt.savefig(self.chart_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

    def _build_pipelines(self, n_train, n_features, k_used, depth_used):
        dt_steps = [("norm", Normalizer())]
        if n_train >= 20:
            n_pca_dt = max(2, min(14, n_train - 1, n_features))
            dt_steps.append(("pca", PCA(n_components=n_pca_dt, random_state=42)))
        dt_steps.append(
            (
                "dt",
                DecisionTreeClassifier(
                    criterion="gini",
                    min_samples_leaf=4,
                    max_depth=depth_used,
                    random_state=42,
                ),
            )
        )
        dt_model = Pipeline(dt_steps)

        knn_steps = [("norm", Normalizer())]
        if n_train >= 30:
            n_pca_knn = max(2, min(64, n_train - 1, n_features))
            knn_steps.append(("pca", PCA(n_components=n_pca_knn, random_state=42)))
        knn_steps.append(
            (
                "knn",
                KNeighborsClassifier(
                    n_neighbors=k_used, weights="distance", metric="cosine"
                ),
            )
        )
        knn_model = Pipeline(knn_steps)
        return dt_model, knn_model

    def train(self, k_neighbors=5, max_depth=None, test_size=0.2):
        counts = self.get_dataset_counts()
        kurang = [cls for cls, cnt in counts.items() if cnt < 2]
        if kurang:
            daftar = ", ".join([f"dataset/{c} ({counts[c]} gambar)" for c in kurang])
            raise ValueError(
                f"Minimal butuh 2 gambar per kelas untuk training & testing. "
                f"Folder yang masih kurang: {daftar}."
            )

        X, y, skipped, valid_per_class = self._load_dataset()
        kurang_valid = [cls for cls, cnt in valid_per_class.items() if cnt < 2]
        if kurang_valid:
            daftar = ", ".join(
                [f"dataset/{c} ({valid_per_class[c]} gambar valid)" for c in kurang_valid]
            )
            raise ValueError(
                f"Sebagian file rusak/tidak bisa dibaca. Minimal 2 gambar valid per kelas. "
                f"Folder yang kurang: {daftar}."
            )

        total_samples = len(y)
        test_size = float(test_size)
        if not (0.1 <= test_size <= 0.5):
            test_size = 0.2

        n_test = int(round(total_samples * test_size))
        use_stratify = n_test >= len(CLASSES) and (total_samples - n_test) >= len(
            CLASSES
        )

        if use_stratify:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=42, stratify=y
            )
        else:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=max(len(CLASSES), n_test), random_state=42
            )

        k_used = max(1, min(int(k_neighbors), len(X_train)))
        depth_used = int(max_depth) if max_depth else 8

        dt_model, knn_model = self._build_pipelines(
            len(X_train), X.shape[1], k_used, depth_used
        )
        dt_model.fit(X_train, y_train)
        knn_model.fit(X_train, y_train)

        dt_eval = self._evaluate_model(dt_model, X_test, y_test)
        knn_eval = self._evaluate_model(knn_model, X_test, y_test)

        # Hitung 5-Fold Cross-Validation agar evaluasi lebih objektif
        min_cls = min(valid_per_class.values())
        if min_cls >= 5:
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            dt_cv, knn_cv = self._build_pipelines(
                int(total_samples * 0.8), X.shape[1], k_used, depth_used
            )
            dt_eval["cv_accuracy"] = round(
                float(cross_val_score(dt_cv, X, y, cv=cv).mean()) * 100, 2
            )
            knn_eval["cv_accuracy"] = round(
                float(cross_val_score(knn_cv, X, y, cv=cv).mean()) * 100, 2
            )

        if knn_eval["accuracy"] > dt_eval["accuracy"]:
            best_model = "K-Nearest Neighbor (KNN)"
        elif dt_eval["accuracy"] > knn_eval["accuracy"]:
            best_model = "Decision Tree"
        elif knn_eval["f1_score"] >= dt_eval["f1_score"]:
            best_model = "K-Nearest Neighbor (KNN) (Seimbang)"
        else:
            best_model = "Decision Tree (Seimbang)"

        self._generate_evaluation_chart(dt_eval, knn_eval, k_used, depth_used)

        metadata = {
            "trained_at": datetime.now().strftime("%d-%m-%Y %H:%M:%S"),
            "total_samples": int(total_samples),
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
            "skipped_files": int(skipped),
            "feature_count": int(X.shape[1]),
            "params": {
                "k_neighbors": k_used,
                "max_depth": depth_used,
                "test_size": test_size,
            },
            "best_model": best_model,
            "decision_tree": dt_eval,
            "knn": knn_eval,
        }

        self.dt_model = dt_model
        self.knn_model = knn_model
        self.metadata = metadata

        joblib.dump(
            {
                "dt_model": self.dt_model,
                "knn_model": self.knn_model,
                "metadata": self.metadata,
            },
            self.model_path,
        )

        return metadata

    def _format_proba_dict(self, model, proba_vec):
        model_classes = [str(c) for c in model.classes_]
        probs = {cls: 0.0 for cls in CLASSES}
        for cls_name, p in zip(model_classes, proba_vec):
            probs[cls_name] = round(float(p) * 100, 2)
        pred_cls = max(probs, key=probs.get)
        return {
            "predicted_class": pred_cls,
            "predicted_label": CLASS_LABELS.get(pred_cls, pred_cls),
            "confidence": probs.get(pred_cls, 0.0),
            "probabilities": probs,
        }

    def _predict_multi_region(self, orig_img, comp_boxes, fg_cov):
        """Memindai sub-area kandidat ketika terdeteksi banyak ikan atau area penuh."""
        sess, in_name = _get_embed_session(self.base_dir)
        boxes = list(comp_boxes)
        if len(boxes) < 2 and fg_cov > 0.62:
            boxes = [
                (0.0, 0.0, 0.58, 0.58),
                (0.42, 0.0, 1.0, 0.58),
                (0.0, 0.42, 0.58, 1.0),
                (0.42, 0.42, 1.0, 1.0),
            ]
        if not boxes:
            return None, None, []

        ow, oh = orig_img.size
        tensors = []
        for x1, y1, x2, y2 in boxes:
            crop = orig_img.crop(
                (int(x1 * ow), int(y1 * oh), int(x2 * ow), int(y2 * oh))
            )
            crop.thumbnail((256, 256), Image.Resampling.BILINEAR)
            norm_c, _ = _normalize_lighting(crop)
            tensors.append(_to_onnx_tensor(norm_c))

        embs = _l2_normalize(sess.run(None, {in_name: np.stack(tensors, axis=0)})[0])
        dt_probas = self.dt_model.predict_proba(embs)
        knn_probas = self.knn_model.predict_proba(embs)

        fish_classes = [c for c in CLASSES if c != "bukan_ikan"]
        knn_cls_list = [str(c) for c in self.knn_model.classes_]
        region_preds = []
        fish_dt_vecs, fish_knn_vecs = [], []

        for idx, (dt_p, knn_p) in enumerate(zip(dt_probas, knn_probas)):
            top_knn_cls = knn_cls_list[int(np.argmax(knn_p))]
            top_knn_conf = float(np.max(knn_p))
            region_preds.append(
                {
                    "region": idx + 1,
                    "label": CLASS_LABELS.get(top_knn_cls, top_knn_cls),
                    "confidence": round(top_knn_conf * 100, 1),
                }
            )
            if top_knn_cls in fish_classes and top_knn_conf >= 0.35:
                fish_dt_vecs.append(dt_p * top_knn_conf)
                fish_knn_vecs.append(knn_p * top_knn_conf)

        if not fish_knn_vecs:
            return None, None, region_preds

        avg_dt = np.sum(fish_dt_vecs, axis=0)
        avg_dt = avg_dt / (avg_dt.sum() + 1e-8)
        avg_knn = np.sum(fish_knn_vecs, axis=0)
        avg_knn = avg_knn / (avg_knn.sum() + 1e-8)
        return avg_dt, avg_knn, region_preds

    def predict(self, image_source, crop_box=None):
        if self.dt_model is None or self.knn_model is None:
            raise ValueError(
                "Model belum dilatih. Silakan klik tombol 'Latih Model (Decision Tree & KNN)' terlebih dahulu."
            )

        if isinstance(image_source, Image.Image):
            orig_img = image_source.convert("RGB")
        else:
            with Image.open(image_source) as im:
                orig_img = ImageOps.exif_transpose(im).convert("RGB")

        if crop_box is not None:
            ow, oh = orig_img.size
            x1, y1, x2, y2 = crop_box
            orig_img = orig_img.crop(
                (
                    max(0, min(ow - 2, int(round(x1 * ow)))),
                    max(0, min(oh - 2, int(round(y1 * oh)))),
                    max(2, min(ow, int(round(x2 * ow)))),
                    max(2, min(oh, int(round(y2 * oh)))),
                )
            )

        sess, in_name = _get_embed_session(self.base_dir)
        norm_im, full_tensor, crop_tensor, comp_boxes, fg_cov, summary = (
            _prepare_image_views(orig_img)
        )

        batch = [full_tensor]
        has_crop = crop_tensor is not None
        if has_crop:
            batch.append(crop_tensor)
        batch.append(_to_onnx_tensor(ImageOps.mirror(norm_im)))

        embs = _l2_normalize(sess.run(None, {in_name: np.stack(batch, axis=0)})[0])
        full_emb = _l2_normalize(0.65 * embs[0] + 0.35 * embs[-1])
        feats = _l2_normalize(0.60 * full_emb + 0.40 * embs[1]) if has_crop else full_emb
        feats_2d = feats.reshape(1, -1)

        dt_proba = self.dt_model.predict_proba(feats_2d)[0]
        knn_proba = self.knn_model.predict_proba(feats_2d)[0]

        region_preds = []
        is_multi = crop_box is None and (len(comp_boxes) >= 2 or fg_cov > 0.62)
        if is_multi:
            reg_dt, reg_knn, region_preds = self._predict_multi_region(
                orig_img, comp_boxes, fg_cov
            )
            if reg_dt is not None and reg_knn is not None:
                dt_proba = 0.45 * dt_proba + 0.55 * reg_dt
                knn_proba = 0.45 * knn_proba + 0.55 * reg_knn

        dt_res = self._format_proba_dict(self.dt_model, dt_proba)
        knn_res = self._format_proba_dict(self.knn_model, knn_proba)
        summary["mode_multi_objek"] = bool(is_multi and len(region_preds) > 0)
        summary["deteksi_wilayah"] = region_preds

        return {
            "decision_tree": dt_res,
            "knn": knn_res,
            "sepakat": dt_res["predicted_class"] == knn_res["predicted_class"],
            "visual_summary": summary,
        }
