"""Inference adapters for the supplied research repository."""
import os
from pathlib import Path
from io import BytesIO
import base64
from threading import Lock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
THRESHOLD = 0.1  # inference/predict.py; not a clinically validated threshold


def select_predictions(probs, class_names):
    probs = np.asarray(probs, dtype=float)
    if probs.shape != (len(class_names),) or not np.isfinite(probs).all() or (probs < 0).any() or (probs > 1).any():
        raise ValueError("Invalid model scores")
    order = np.argsort(-probs, kind="stable")
    if str(class_names[int(order[0])]).lower() == "other":
        return [], "other_top1"
    rows = [
        {"label": class_names[int(i)], "score": float(probs[i])}
        for i in order[:3]
        if probs[i] > THRESHOLD and str(class_names[int(i)]).lower() != "other"
    ]
    return rows, None if rows else "below_threshold"


class Predictor:
    def __init__(self):
        import torch
        self.torch = torch
        self.kind = os.getenv("RESKUE_MODEL", "derm_top10")
        self.device = torch.device("cpu")
        self.lock = Lock()
        self.explain = os.getenv("RESKUE_EXPLAIN", "0") == "1"
        if self.kind in {"derm_top10", "c24"}:
            from inference.predict import load_classifier
            default = ROOT / "outputs/derm_top10/derm_top10_best.pt"
            self.path = Path(os.getenv("RESKUE_CHECKPOINT", str(default)))
            self.model, self.class_names = load_classifier(self.path, self.device)
            from training.extract_derm_embeddings import load_derm_foundation
            self.infer = load_derm_foundation()
            if self.kind == "c24":
                import joblib

                self.c24_artifact = joblib.load(os.environ["RESKUE_C24_CHECKPOINT"])
                if self.c24_artifact["config"]["name"] != "BC_partial_balanced":
                    raise ValueError("Expected C24 BC_partial_balanced")
        elif self.kind == "efficientnet":
            from models import ImageClassifier
            from torchvision import transforms
            default = ROOT / "outputs/class_weighted/image_best.pt"
            self.path = Path(os.getenv("RESKUE_CHECKPOINT", str(default)))
            ckpt = torch.load(self.path, map_location="cpu", weights_only=True)
            if ckpt.get("mode") != "image":
                raise ValueError("Expected an image-only checkpoint")
            mapping = ckpt["class_map"]
            if sorted(mapping.values()) != list(range(len(mapping))):
                raise ValueError("Invalid class map")
            self.class_names = {i: name for name, i in mapping.items()}
            self.model = ImageClassifier(len(mapping), pretrained=False)
            self.model.load_state_dict(ckpt["model"], strict=True)
            self.model.eval()
            self.transform = transforms.Compose([
                transforms.Resize((300, 300)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ])
        else:
            raise ValueError("RESKUE_MODEL must be derm_top10, efficientnet, or c24")

    def predict(self, image, metadata):
        # metadata is validated by the API yet not consumed by these image-only models.
        with self.lock:
            heatmap = None
            target = None
            metadata_used = False
            explanation_error = False
            if self.kind in {"derm_top10", "c24"}:
                from inference.predict import predict_batch, preprocess_image
                image = preprocess_image(image)
                image_probs = predict_batch([image], self.model, self.infer)[0]
                probs = image_probs
                if self.kind == "c24":
                    from inference.c24 import encode_web_metadata, predict_c24

                    vector = encode_web_metadata(metadata, self.c24_artifact["feature_names"])
                    metadata_used = bool(vector.any())
                    probs = predict_c24(
                        probs[None, :], vector[None, :], [metadata_used], self.c24_artifact
                    )[0]
            else:
                with self.torch.inference_mode():
                    logits = self.model(self.transform(image).unsqueeze(0))
                    probs = self.torch.softmax(logits, dim=1)[0].cpu().numpy()
            predictions, reason = select_predictions(probs, self.class_names)
            if self.explain and predictions and self.kind in {"derm_top10", "c24"}:
                try:
                    target = int(np.argmax(probs))
                    heatmap = self._occlusion(image, image_probs, target)
                except Exception:
                    # Prediction is still available; never pretend XAI succeeded.
                    explanation_error = True
            return {
                "predictions": predictions,
                "isUncertain": reason is not None,
                "uncertainReason": reason,
                "heatmapUrl": heatmap,
                "explanationModel": "derm_top10" if heatmap else None,
                "explanationTarget": self.class_names[target] if heatmap else None,
                "explanationMethod": "occlusion_sensitivity" if heatmap else None,
                "explanationStatus": "ready" if heatmap else ("failed" if explanation_error else "not_generated"),
                "model": self.kind,
                "metadataUsed": metadata_used,
                "numClasses": len(self.class_names),
            }

    def _occlusion(self, image, probs, target):
        from xai.occlusion_sensitivity import occlusion_sensitivity
        from scipy.ndimage import gaussian_filter
        from matplotlib import colormaps
        from PIL import Image
        result = occlusion_sensitivity(
            image, self.model, self.infer, probs, [target]
        )
        raw = result["heatmaps"][target]
        normal = np.clip(gaussian_filter(raw / max(float(raw.max()), 1e-8), sigma=12), 0, 1)
        alpha = 0.45 * normal[..., None]
        overlay = np.asarray(image) / 255.0 * (1-alpha) + colormaps["jet"](normal)[..., :3] * alpha
        buf = BytesIO()
        Image.fromarray((np.clip(overlay, 0, 1) * 255).astype("uint8")).save(buf, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
