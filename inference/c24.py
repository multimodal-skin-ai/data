import numpy as np
from scipy.special import expit, softmax

def normalize_probabilities(probs):
    probs = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    return probs / probs.sum(axis=1, keepdims=True)

def predict_c24(image_probs, metadata, metadata_present, artifact):
    probs = normalize_probabilities(image_probs)
    metadata = np.asarray(metadata, dtype=np.float64)
    present = np.asarray(metadata_present, dtype=bool)
    cols = np.asarray(artifact["feature_indices"], dtype=int)

    assert probs.shape == (len(metadata), 10)
    assert metadata.shape == (len(probs), 34)
    assert present.shape == (len(probs),)

    centered = (metadata[:, cols] - artifact["mean"]) * present[:, None]
    delta = centered @ artifact["W"]

    confidence = probs.max(axis=1)
    entropy = -(probs * np.log(probs)).sum(axis=1) / np.log(10)
    magnitude = np.abs(delta).mean(axis=1)
    gate_inputs = np.column_stack([
        np.ones(len(probs)),
        confidence - 0.5,
        entropy - 0.5,
        magnitude / (0.2 + magnitude) - 0.5,
    ])
    gate = expit(gate_inputs @ artifact["theta"])
    correction = gate[:, None] * delta - artifact["correction_bias"]

    fused = softmax(np.log(probs) + correction * present[:, None], axis=1)
    fused[~present] = probs[~present]
    return fused

def encode_web_metadata(payload, feature_names):
    positions = {name: i for i, name in enumerate(feature_names)}
    vector = np.zeros(len(feature_names), dtype=np.float64)

    groups = {
        "body_parts": [f"body_parts_{x}" for x in payload["bodyParts"]],
        "condition_symptoms": [
            f"condition_symptoms_{x}"
            for x in payload["symptoms"]
            if x != "no_relevant_experience"
        ],
        "textures": list(payload.get("textures", [])),
    }

    for group, selected in groups.items():
        for name in selected:
            vector[positions[name]] = 1.0
        vector[positions[f"{group}_has_recorded_yes"]] = float(bool(selected))

    vector[positions[f"duration_{payload['duration']}"]] = 1.0
    return vector
