"""Photo-to-coordinate inference for the saved mainland-Spain soft models.

No fitting, downloads, evaluation labels or coordinate-bearing image metadata
are used during prediction. See docs/PREDICTOR.md for the public interface.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import threading
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics.pairwise import cosine_distances
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
MODEL_NAMES = ("full_expansion_v1", "soft_weighting_v1")


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _rows(path):
    with Path(path).open(newline="") as handle:
        return list(csv.DictReader(handle))


def _checked_features(path, digest):
    if _sha(path) != digest:
        raise ValueError(f"Embedding checksum mismatch: {path}")
    return np.load(path, mmap_mode="r")


class GeoPredictor:
    """Load references once; load the frozen image encoder on first image use.

    ``predict`` accepts a path or a Pillow Image and returns a JSON-safe dict.
    Only pixels enter the encoder. Input images are converted to RGB without
    EXIF rotation, matching the evaluated preprocessing exactly.
    """

    def __init__(self, model="full_expansion_v1", *, root=ROOT, device="auto"):
        if model not in MODEL_NAMES:
            raise ValueError(f"model must be one of {MODEL_NAMES}")
        if device not in ("auto", "cpu", "mps", "cuda"):
            raise ValueError("device must be auto, cpu, mps or cuda")
        self.root = Path(root).resolve()
        self.model_name = model
        self.requested_device = device
        self._encoder = self._processor = self._torch = None
        self.device = None
        self._lock = threading.RLock()
        model_path = self.root / f"data/models/{model}.joblib"
        package = joblib.load(model_path)
        self.model_sha256 = _sha(model_path)
        self.classifier = package["area_model"]["classifier"]
        self.labels = np.asarray(package["area_model"]["training_labels"])
        self.strength = float(package["selected_lambda"])
        self.k = int(package.get("k", package.get("soft_weighting", {}).get("k", 5)))
        protocol = self.root / f"results/{model}/protocol.json"
        if _sha(protocol) != package["protocol_sha256"]:
            raise ValueError("Model protocol checksum mismatch")
        if model == "full_expansion_v1":
            config = json.loads(protocol.read_text())
            manifest = self.root / f"results/{model}/training_manifest.csv"
            if _sha(manifest) != config["training_manifest_sha256"]:
                raise ValueError("Training manifest checksum mismatch")
            self.references = _rows(manifest)
            features = _checked_features(self.root / package["embedding_path"], package["embedding_sha256"])
        else:
            expansion_config = json.loads((self.root / "results/data_expansion_v2/protocol.json").read_text())
            for relative, key in [("audit/split_v1.csv", "old_split_sha256"), ("results/data_expansion_v2/additional_training.csv", "additional_training_sha256")]:
                if _sha(self.root / relative) != expansion_config[key]:
                    raise ValueError("Training metadata checksum mismatch")
            pilot = _rows(self.root / "audit/split_v1.csv")
            indices = [i for i, row in enumerate(pilot) if row["split"] == "train"]
            self.references = [pilot[i] for i in indices] + _rows(
                self.root / "results/data_expansion_v2/additional_training.csv"
            )
            pilot_meta = json.loads((self.root / "results/streetclip_v1/extraction.json").read_text())
            extra_meta = json.loads((self.root / "results/data_expansion_v2/extraction.json").read_text())
            features = np.concatenate([
                _checked_features(self.root / "data/embeddings/pilot_streetclip.npy", pilot_meta["embedding_sha256"])[indices],
                _checked_features(self.root / "data/embeddings/expansion_v2_streetclip.npy", extra_meta["embedding_sha256"]),
            ])
        if [row["id"] for row in self.references] != package["training_ids"]:
            raise ValueError("Training IDs and feature order disagree")
        self.features = np.asarray(features, dtype=np.float64)
        self.latlon = np.array([[float(r["latitude"]), float(r["longitude"])] for r in self.references])
        if "training_latlon" in package and not np.array_equal(self.latlon, package["training_latlon"]):
            raise ValueError("Training coordinates disagree with model package")
        if self.features.shape != (len(self.references), 768) or len(self.labels) != len(self.references):
            raise ValueError("Invalid reference array shapes")
        if not np.isfinite(self.features).all() or np.any(np.linalg.norm(self.features, axis=1) == 0):
            raise ValueError("Invalid reference features")
        self._class_columns = np.searchsorted(self.classifier.classes_, self.labels)
        if not np.array_equal(self.classifier.classes_[self._class_columns], self.labels):
            raise ValueError("Unknown reference area labels")
        self.revision = json.loads((self.root / "results/streetclip_v1/model_provenance.json").read_text())["revision"]
        extraction_names = ["full_expansion_v1"] if model == "full_expansion_v1" else ["streetclip_v1", "data_expansion_v2"]
        for name in extraction_names:
            extraction = json.loads((self.root / f"results/{name}/extraction.json").read_text())
            if extraction.get("revision", extraction.get("model", {}).get("revision")) != self.revision:
                raise ValueError("Encoder revision differs from cached reference features")

    def _load_encoder(self):
        if self._encoder is not None:
            return
        os.environ.setdefault("HF_HOME", str(self.root / ".cache/huggingface"))
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        import torch
        from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection
        device = self.requested_device
        if device == "auto":
            device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
        if device == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS is unavailable; use device='cpu' or run with GPU access")
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; use device='cpu'")
        torch.set_num_threads(6)
        processor = CLIPImageProcessor.from_pretrained(
            "geolocal/StreetCLIP", revision=self.revision, local_files_only=True,
            cache_dir=str(self.root / ".cache/huggingface/hub"),
        )
        encoder = CLIPVisionModelWithProjection.from_pretrained(
            "geolocal/StreetCLIP", revision=self.revision, local_files_only=True,
            cache_dir=str(self.root / ".cache/huggingface/hub"),
            dtype=torch.float32, attn_implementation="sdpa",
        ).to(device).eval()
        for parameter in encoder.parameters():
            parameter.requires_grad_(False)
        self._torch, self._processor, self._encoder, self.device = torch, processor, encoder, device

    def warmup(self):
        """Load the pinned encoder before accepting live game jobs."""
        with self._lock:
            self._load_encoder()

    def encode(self, images):
        """Encode a nonempty iterable of paths/Pillow images, in batches of 16."""
        from PIL import Image
        images = list(images)
        if not images:
            raise ValueError("Provide at least one image")
        with self._lock:
            self._load_encoder()
            output = []
            for offset in range(0, len(images), 16):
                rgb = []
                for item in images[offset:offset + 16]:
                    if isinstance(item, Image.Image):
                        rgb.append(item.convert("RGB"))
                    else:
                        with Image.open(item) as image:
                            rgb.append(image.convert("RGB"))
                pixels = self._processor(images=rgb, return_tensors="pt")["pixel_values"].to(self.device)
                with self._torch.inference_mode():
                    output.append(self._encoder(pixel_values=pixels).image_embeds.cpu().numpy())
            return np.concatenate(output)

    def predict_embeddings(self, embeddings):
        """Predict from pinned StreetCLIP features; also used for equivalence checks."""
        queries = np.asarray(embeddings, dtype=np.float64)
        if queries.ndim == 1:
            queries = queries[None, :]
        if queries.ndim != 2 or queries.shape[1] != 768 or not len(queries):
            raise ValueError("Expected a nonempty (N, 768) feature array")
        if not np.isfinite(queries).all() or np.any(np.linalg.norm(queries, axis=1) == 0):
            raise ValueError("Query features must be finite and nonzero")
        results = []
        with self._lock, threadpool_limits(limits=6):
            for offset in range(0, len(queries), 64):
                query = queries[offset:offset + 64]
                distance = np.maximum(cosine_distances(query, self.features), 0)
                probability = self.classifier.predict_proba(query)
                cost = distance - self.strength * np.log(np.maximum(probability[:, self._class_columns], 1e-12))
                # Preserve the evaluated top-20 partition then top-five ordering.
                indices = np.argpartition(cost, 19, axis=1)[:, :20]
                order = np.argsort(np.take_along_axis(cost, indices, axis=1), axis=1, kind="stable")
                indices = np.take_along_axis(indices, order, axis=1)[:, :self.k]
                cosine = np.take_along_axis(distance, indices, axis=1)
                zero = cosine == 0
                raw = np.where(zero.any(axis=1, keepdims=True), zero.astype(float), 1 / np.maximum(cosine, np.finfo(float).tiny))
                weight = raw / raw.sum(axis=1, keepdims=True)
                rad = np.radians(self.latlon[indices])
                hav = np.sin((rad[:, :, None, 0] - rad[:, None, :, 0]) / 2) ** 2
                hav += np.cos(rad[:, :, None, 0]) * np.cos(rad[:, None, :, 0]) * np.sin((rad[:, :, None, 1] - rad[:, None, :, 1]) / 2) ** 2
                pair = 2 * 6371.0088 * np.arcsin(np.sqrt(np.clip(hav, 0, 1)))
                chosen = np.argmin((pair * weight[:, None, :]).sum(axis=2), axis=1)
                for i, refs in enumerate(indices):
                    selected = int(refs[chosen[i]])
                    matches = []
                    for rank, ref in enumerate(refs):
                        row = self.references[ref]
                        matches.append({
                            "rank": rank + 1, "reference_id": row["id"],
                            "latitude": float(self.latlon[ref, 0]), "longitude": float(self.latlon[ref, 1]),
                            "image_path": str(self.root / "data/images/train" / f"{row['id']}.jpg"),
                            "cosine_similarity": float(1 - cosine[i, rank]),
                            "ranking_score": float(1 - cost[i, ref]),
                            "area_probability": float(probability[i, self._class_columns[ref]]),
                            "aggregation_weight": float(weight[i, rank]),
                            "selected": bool(rank == chosen[i]),
                        })
                    results.append({
                        "latitude": float(self.latlon[selected, 0]), "longitude": float(self.latlon[selected, 1]),
                        "selected_reference_id": self.references[selected]["id"], "matches": matches,
                        "model": self.model_name, "model_sha256": self.model_sha256,
                        "reference_count": len(self.references), "encoder_revision": self.revision,
                    })
        return results

    def predict_many(self, images):
        return self.predict_embeddings(self.encode(images))

    def predict(self, image):
        started = time.perf_counter()
        result = self.predict_many([image])[0]
        result["elapsed_seconds"] = time.perf_counter() - started
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--model", choices=MODEL_NAMES, default=MODEL_NAMES[0])
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    args = parser.parse_args()
    result = GeoPredictor(args.model, device=args.device).predict(args.image)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
