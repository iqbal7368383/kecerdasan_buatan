import io
from flask import Flask, jsonify, render_template, request
from ml import FishClassifier

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # Maksimal upload 10 MB

classifier = FishClassifier()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/status", methods=["GET"])
def api_status():
    return jsonify({"status": "success", "data": classifier.get_status()})


@app.route("/api/train", methods=["POST"])
def api_train():
    payload = request.get_json(silent=True) or {}

    try:
        k_neighbors = int(payload.get("k_neighbors", 5))
        if k_neighbors < 1:
            raise ValueError("Nilai K pada KNN minimal 1.")

        raw_depth = payload.get("max_depth", "")
        if raw_depth in ("", None, "none", "None"):
            max_depth = None
        else:
            max_depth = int(raw_depth)
            if max_depth < 1:
                raise ValueError("Nilai max_depth Decision Tree minimal 1.")

        test_size = float(payload.get("test_size", 0.2))

        result = classifier.train(
            k_neighbors=k_neighbors,
            max_depth=max_depth,
            test_size=test_size,
        )
        return jsonify({"status": "success", "data": result})
    except ValueError as err:
        return jsonify({"status": "error", "message": str(err)}), 400
    except Exception as err:
        return (
            jsonify(
                {
                    "status": "error",
                    "message": f"Terjadi kesalahan saat training: {err}",
                }
            ),
            500,
        )


@app.route("/api/predict", methods=["POST"])
def api_predict():
    if "file" not in request.files:
        return (
            jsonify(
                {
                    "status": "error",
                    "message": "Tidak ada file gambar yang diunggah.",
                }
            ),
            400,
        )

    uploaded = request.files["file"]
    if not uploaded or uploaded.filename == "":
        return (
            jsonify(
                {
                    "status": "error",
                    "message": "Nama file kosong. Pilih gambar ikan terlebih dahulu.",
                }
            ),
            400,
        )

    try:
        image_bytes = io.BytesIO(uploaded.read())
        crop_box = None
        raw_crop = request.form.get("crop_box", "").strip()
        if raw_crop:
            parts = [float(v) for v in raw_crop.split(",")]
            if len(parts) == 4 and parts[2] > parts[0] and parts[3] > parts[1]:
                crop_box = tuple(max(0.0, min(1.0, v)) for v in parts)
        result = classifier.predict(image_bytes, crop_box=crop_box)
        return jsonify({"status": "success", "data": result})
    except ValueError as err:
        return jsonify({"status": "error", "message": str(err)}), 400
    except Exception as err:
        return (
            jsonify(
                {
                    "status": "error",
                    "message": f"Gagal memproses gambar. Pastikan file berupa JPG/PNG valid. Detail: {err}",
                }
            ),
            400,
        )


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)