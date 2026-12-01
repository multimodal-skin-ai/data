import time
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from scipy.ndimage import gaussian_filter
from inference.predict import predict_batch, preprocess_image

PATCH_SIZE = 112
STRIDE = 112
BATCH_SIZE = 2


# ========================================
# 1. 이미지의 일부 영역을 가린 이미지와 해당 영역의 좌표 생성
# ========================================
def generate_occluded_images(image, patch_size=PATCH_SIZE, stride=STRIDE):
    image = np.asarray(image.convert('RGB'))
    h, w = image.shape[:2]

    # 가림 영역 사이에 빈 공간이 생기지 않도록 설정값 검증
    if not 0 < stride <= patch_size <= min(h, w):
        raise ValueError('Require 0 < stride <= patch_size <= image dimensions')

    # 검은색 대신 원본 이미지의 채널별 평균 RGB 값으로 가림
    fill = image.mean(axis=(0, 1)).astype(np.uint8)

    # 각 축의 가림 시작 좌표 계산
    def starts(length):
        values = list(range(0, length - patch_size + 1, stride))

        if values[-1] != length - patch_size:
            values.append(length - patch_size)

        return values

    images, positions = [], []

    for y in starts(h):
        for x in starts(w):
            occluded = image.copy()
            occluded[y:y+patch_size, x:x+patch_size] = fill

            images.append(Image.fromarray(occluded))
            positions.append((x, y))

    return images, positions


# ========================================
# 2. 원본과 가림 이미지의 예측 점수 차이로 클래스별 Heatmap 생성
# ========================================
def occlusion_sensitivity(
    image,
    classifier,
    infer,
    original_probs,
    target_classes,
    patch_size=PATCH_SIZE,
    stride=STRIDE,
    batch_size=BATCH_SIZE
):
    if batch_size < 1:
        raise ValueError('batch_size must be positive')

    start = time.perf_counter()

    # 질환 분류 과정과 동일한 이미지 전처리 적용
    image = preprocess_image(image)
    w, h = image.size

    # 기존 질환 분류 결과에서 원본 이미지의 예측 점수와 Heatmap 생성 대상 클래스 추출
    original_probs = np.asarray(original_probs, dtype=np.float32)
    target_classes = [int(c) for c in target_classes]

    if original_probs.ndim != 1 or not np.isfinite(original_probs).all():
        raise ValueError('Invalid original probabilities')
    if not target_classes or any(c < 0 or c >= len(original_probs) for c in target_classes):
        raise ValueError('Invalid target classes')

    # 가려진 이미지와 좌표를 동일한 순서로 저장
    images, positions = generate_occluded_images(image, patch_size, stride)

    # 배치 단위로 추론하고 모든 클래스의 점수를 저장하여 재사용
    all_probs = np.concatenate([
        predict_batch(
            images[i:i+batch_size], classifier, infer
        )
        for i in tqdm(
            range(0, len(images), batch_size),
            desc="Generating Occlusion Heatmaps",
            unit="batch"
        )
    ], axis=0)

    if all_probs.shape != (len(images), len(original_probs)):
        raise ValueError('Prediction shape mismatch')
    if not np.isfinite(all_probs).all():
        raise ValueError('Invalid occluded image probabilities')

    # 선택된 질환별로 독립적인 중요도 맵 계산
    heatmaps = {}

    for c in target_classes:
        heatmap = np.zeros((h, w), dtype=np.float32)
        counts = np.zeros_like(heatmap)

        for i, (x, y) in enumerate(positions):
            # 현재 가림 패치에 해당하는 픽셀 영역 선택
            region = np.s_[y:y+patch_size, x:x+patch_size]

            # 가렸을 때 점수가 감소할수록 해당 질환 예측에 기여한 영역으로 판단
            heatmap[region] += original_probs[c] - all_probs[i, c]

            # 겹치는 패치의 영향을 평균 내기 위해 가림 횟수 누적
            counts[region] += 1

        # 중복 영역 평균 계산 후 양의 기여도만 유지 (음수는 0으로 처리)
        heatmaps[c] = np.maximum(heatmap / np.maximum(counts, 1), 0)

    return dict(
        image=image,
        original_probs=original_probs,
        target_classes=target_classes,
        heatmaps=heatmaps,
        num_occlusions=len(images),
        elapsed_time=time.perf_counter()-start
    )


# ========================================
# 3. 원본 이미지와 질환별 Heatmap을 함께 시각화
# ========================================
def visualize_occlusion(result, class_names, alpha=0.45, save_path=None, show=True):
    # 이미지 픽셀값을 0~1 범위로 변환
    image = np.asarray(result['image']) / 255.0
    classes = result['target_classes']
    heatmaps = result['heatmaps']

    # 질환 간 비교를 위해 모든 Heatmap에 동일한 정규화 기준 적용
    max_value = max(float(h.max()) for h in heatmaps.values())

    # 원본 이미지 1개와 대상 질환 수만큼의 그래프 생성
    fig, axes = plt.subplots(1, len(classes)+1, figsize=(5*(len(classes)+1), 5))

    axes[0].imshow(image)
    axes[0].set_title('Original Image')
    axes[0].axis('off')

    for ax, c in zip(axes[1:], classes):
        # 중요도를 0~1 범위로 정규화 (0으로 나누는 경우 방지)
        normalized = heatmaps[c] / max(max_value, 1e-8)

        # Heatmap 경계를 부드럽게 처리
        # normalized = gaussian_filter(normalized, sigma=12)
        # normalized = np.clip(normalized, 0, 1)

        # 중요도에 따라 색상 매핑
        colored = plt.get_cmap('jet')(normalized)[..., :3]

        # 중요도가 높은 영역일수록 Heatmap 색상을 강하게 표시
        weight = alpha * normalized[..., None]

        # 원본 이미지와 Heatmap 합성
        ax.imshow(np.clip(image*(1-weight)+colored*weight, 0, 1))
        ax.set_title(f"{class_names[c]}\nModel score: {result['original_probs'][c]:.2%}")
        ax.axis('off')

    fig.tight_layout()

    # 저장 경로가 지정된 경우 시각화 결과를 이미지 파일로 저장
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')

    # 화면 출력 여부에 따라 그래프 표시
    if show:
        plt.show()
    else:
        plt.close(fig)

    print(f"Occlusion count: {result['num_occlusions']}")
    print(f"Elapsed time: {result['elapsed_time']:.2f}s")

    return fig