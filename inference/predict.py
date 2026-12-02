import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from models.backbones.derm_foundation import DermClassifier
from training.extract_derm_embeddings import (
    load_derm_foundation,
    infer_batch
)

IMAGE_SIZE = 448
TOP_K = 3
PROBABILITY_THRESHOLD = 0.1

DEFAULT_CHECKPOINT = Path("outputs/derm_top10/derm_top10_best.pt")


# ========================================
# 1. 학습된 분류기 로딩
# ========================================
def load_classifier(checkpoint_path, device):
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    # 학습 당시 저장한 모델 설정 및 클래스 매핑
    embedding_dim = checkpoint["embedding_dim"]
    num_classes = checkpoint["num_classes"]
    class_map = checkpoint["class_map"]

    if sorted(class_map.values()) != list(range(num_classes)):
        raise ValueError("클래스 인덱스 오류")

    idx_to_class = {
        idx: name
        for name, idx in class_map.items()
    }

    # 학습 당시와 동일한 모델 구조 생성
    classifier = DermClassifier(
        input_dim=embedding_dim,
        num_classes=num_classes
    ).to(device)

    # 학습된 모델 가중치 로딩
    classifier.load_state_dict(checkpoint["model"])
    classifier.eval()

    return classifier, idx_to_class


# ========================================
# 2. 이미지 전처리
# ========================================
def preprocess_image(image):
    # 파일 경로로 전달된 경우 이미지 로드
    if not isinstance(image, Image.Image):
        with Image.open(image) as img:
            image = img.convert("RGB")

    return image.convert("RGB").resize(
        (IMAGE_SIZE, IMAGE_SIZE)
    )


# ========================================
# 3. 배치 단위 질환 분류
# ========================================
@torch.inference_mode()
def predict_batch(images, classifier, infer):
    classifier.eval()

    # Derm Foundation을 활용한 이미지 임베딩 추출
    embeddings = infer_batch(infer, images)

    device = next(classifier.parameters()).device

    embeddings = torch.as_tensor(
        embeddings,
        dtype=torch.float32,
        device=device
    )

    # 학습된 분류기를 활용한 질환 분류
    logits = classifier(embeddings)

    probabilities = torch.softmax(logits, dim=1)

    return probabilities.cpu().numpy()


# ========================================
# 4. 단일 이미지 질환 분류 및 Top-K 추출
# ========================================
def predict(
    image,
    classifier,
    infer,
    idx_to_class,
    top_k=TOP_K
):
    if top_k < 1:
        raise ValueError("top_k must be positive")

    # 이미지 전처리
    image = preprocess_image(image)

    # 전체 클래스에 대한 예측 확률 계산
    probabilities = predict_batch(
        [image],
        classifier,
        infer
    )[0]

    if len(probabilities) != len(idx_to_class):
        raise ValueError("모델 출력과 클래스 개수 불일치")

    # 예측 확률이 높은 순서대로 Top-K 클래스 추출
    top_classes = np.argsort(
        -probabilities,
        kind="stable"
    )[:top_k]

    top_classes = top_classes[
        probabilities[top_classes] > PROBABILITY_THRESHOLD
    ]

    # 질환별 예측 결과 구성
    predictions = [
        {
            "rank": rank,
            "class_idx": int(class_idx),
            "class_name": idx_to_class[int(class_idx)],
            "probability": float(probabilities[class_idx])
        }
        for rank, class_idx in enumerate(
            top_classes,
            start=1
        )
    ]

    return {
        "image": image,
        "probabilities": probabilities,
        "top_classes": top_classes.tolist(),
        "predictions": predictions,
        "is_uncertain": len(predictions) == 0
    }


# ========================================
# 5. 질환 분류 결과 출력
# ========================================
def print_predictions(result):
    print("\n=== Prediction Results ===")

    if result["is_uncertain"]:
        print("No prediction exceeds the confidence threshold.")
        return

    for prediction in result["predictions"]:
        print(
            f"Top {prediction['rank']}: "
            f"{prediction['class_name']} "
            f"({prediction['probability']:.2%})"
        )


# ========================================
# 6. 메인
# ========================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--top-k", type=int, default=TOP_K)
    parser.add_argument("--explain", action="store_true")
    parser.add_argument("--heatmap-out", type=Path, default=Path("outputs/heatmap.png"))
    args = parser.parse_args()

    if args.top_k < 1:
        parser.error("--top-k must be positive")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 6-1. 학습된 분류기 로딩
    print("Loading classifier...")
    classifier, idx_to_class = load_classifier(
        args.checkpoint,
        device
    )

    # 6-2. Derm Foundation 모델 로딩
    print("Loading Derm Foundation...")
    infer = load_derm_foundation()

    # 6-3. 질환 분류
    result = predict(
        image=args.image,
        classifier=classifier,
        infer=infer,
        idx_to_class=idx_to_class,
        top_k=args.top_k
    )

    print_predictions(result)

    # 6-4. Occlusion Sensitivity 실행 (선택)
    if args.explain and not result["is_uncertain"]:
        from xai.occlusion_sensitivity import (
            occlusion_sensitivity,
            visualize_occlusion
        )

        print("\nGenerating Occlusion Heatmaps...")

        # 기존 질환 분류 결과를 전달하여 원본 이미지 중복 추론 방지
        explanation = occlusion_sensitivity(
            image=result["image"],
            classifier=classifier,
            infer=infer,
            original_probs=result["probabilities"],
            target_classes=result["top_classes"][:1]
        )

        # Heatmap 저장 디렉터리 생성
        args.heatmap_out.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        visualize_occlusion(
            explanation,
            idx_to_class,
            save_path=args.heatmap_out,
            show=False
        )

        print(f"Heatmap saved: {args.heatmap_out}")


if __name__ == "__main__":
    main()