"""이미지 전처리 모듈 - 책 촬영 사진 최적화 (그림자 제거, 대비 향상, 샤프닝, 회전)"""

import cv2
import numpy as np
from pathlib import Path


def load_image(image_path: Path) -> np.ndarray:
    """이미지를 로드한다. 한글 경로를 지원한다."""
    buf = np.fromfile(str(image_path), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"이미지를 로드할 수 없습니다: {image_path}")
    return img


def rotate_image(img: np.ndarray, angle: int) -> np.ndarray:
    """이미지를 시계방향으로 지정 각도만큼 회전한다."""
    if angle == 90:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    elif angle == 180:
        return cv2.rotate(img, cv2.ROTATE_180)
    elif angle == 270:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    elif angle == 0:
        return img
    h, w = img.shape[:2]
    center = (w // 2, h // 2)
    matrix = cv2.getRotationMatrix2D(center, -angle, 1.0)
    cos = np.abs(matrix[0, 0])
    sin = np.abs(matrix[0, 1])
    new_w = int(h * sin + w * cos)
    new_h = int(h * cos + w * sin)
    matrix[0, 2] += (new_w - w) / 2
    matrix[1, 2] += (new_h - h) / 2
    return cv2.warpAffine(img, matrix, (new_w, new_h), borderValue=(255, 255, 255))


def remove_shadow(img: np.ndarray) -> np.ndarray:
    """책 사진의 그림자/조명 불균일을 제거한다.

    큰 커널의 가우시안 블러로 배경 조명 패턴을 추정한 뒤
    원본에서 나누어 균일한 밝기의 이미지를 만든다.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
    bg = cv2.GaussianBlur(gray, (101, 101), 0)
    normalized = cv2.divide(gray, bg, scale=255)
    if len(img.shape) == 3:
        return cv2.cvtColor(normalized, cv2.COLOR_GRAY2BGR)
    return normalized


def denoise(img: np.ndarray) -> np.ndarray:
    """촬영 노이즈를 제거한다."""
    if len(img.shape) == 3:
        return cv2.fastNlMeansDenoisingColored(img, None, 6, 6, 7, 21)
    return cv2.fastNlMeansDenoising(img, None, 6, 7, 21)


def sharpen(img: np.ndarray) -> np.ndarray:
    """살짝 흐린 텍스트를 선명하게 만든다."""
    kernel = np.array([
        [0, -1, 0],
        [-1, 5, -1],
        [0, -1, 0]
    ], dtype=np.float32)
    return cv2.filter2D(img, -1, kernel)


def enhance_contrast(img: np.ndarray) -> np.ndarray:
    """CLAHE를 사용하여 대비를 향상시킨다."""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    if len(img.shape) == 3:
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = clahe.apply(l)
        lab = cv2.merge([l, a, b])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    return clahe.apply(img)


def to_grayscale_bgr(img: np.ndarray) -> np.ndarray:
    """그레이스케일로 변환 후 BGR 3채널로 복원한다."""
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


# 전처리 단계별 ON/OFF 기본값
DEFAULT_STEPS = {
    "shadow": True,     # 그림자 제거 (책 사진에 효과적)
    "denoise": False,   # 노이즈 제거 (느림, 깨끗한 사진이면 불필요)
    "contrast": True,   # 대비 향상
    "sharpen": False,   # 샤프닝 (흐릿한 사진에만 사용)
    "grayscale": True,  # 그레이스케일 변환
}


def preprocess(image_path: Path, rotate_angle: int = 90,
               steps: dict[str, bool] | None = None) -> np.ndarray:
    """책 촬영 사진 전처리 파이프라인.

    steps 딕셔너리로 각 단계를 ON/OFF 할 수 있다.
    """
    if steps is None:
        steps = DEFAULT_STEPS

    img = load_image(image_path)
    img = rotate_image(img, rotate_angle)

    if steps.get("shadow", False):
        img = remove_shadow(img)
    if steps.get("denoise", False):
        img = denoise(img)
    if steps.get("contrast", False):
        img = enhance_contrast(img)
    if steps.get("sharpen", False):
        img = sharpen(img)
    if steps.get("grayscale", False):
        img = to_grayscale_bgr(img)

    return img
