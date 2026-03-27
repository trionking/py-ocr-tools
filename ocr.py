"""PaddleOCR 기반 이미지 텍스트 추출 프로그램"""

import argparse
import sys
import time
from pathlib import Path

from paddleocr import PaddleOCR

from preprocess import preprocess

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def get_image_files(input_dir: Path) -> list[Path]:
    """지원하는 확장자의 이미지 파일 목록을 반환한다."""
    files = []
    for f in sorted(input_dir.iterdir()):
        if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS:
            files.append(f)
    return files


def run_ocr(ocr_engine: PaddleOCR, img) -> str:
    """OCR을 실행하고 추출된 텍스트를 반환한다."""
    lines = []
    for result in ocr_engine.predict(img):
        texts = result["rec_texts"]
        scores = result["rec_scores"]
        for text, score in zip(texts, scores):
            lines.append(f"{text}\t(confidence: {score:.4f})")
    return "\n".join(lines)


def save_result(output_dir: Path, image_name: str, text: str) -> Path:
    """OCR 결과를 텍스트 파일로 저장한다."""
    output_file = output_dir / f"{image_name}_result.txt"
    output_file.write_text(text, encoding="utf-8")
    return output_file


def main():
    parser = argparse.ArgumentParser(description="PaddleOCR 이미지 텍스트 추출")
    parser.add_argument("--input", required=True, help="입력 이미지 폴더 경로")
    parser.add_argument("--output", default="./output", help="결과 저장 폴더 경로")
    parser.add_argument("--rotate", type=int, default=90, help="시계방향 회전 각도 (기본: 90)")
    args = parser.parse_args()

    input_dir = Path(args.input)
    output_dir = Path(args.output)

    if not input_dir.exists() or not input_dir.is_dir():
        print(f"[오류] 입력 폴더를 찾을 수 없습니다: {input_dir}")
        sys.exit(1)

    output_dir.mkdir(parents=True, exist_ok=True)

    image_files = get_image_files(input_dir)
    if not image_files:
        print(f"[오류] 입력 폴더에 이미지 파일이 없습니다: {input_dir}")
        sys.exit(1)

    total = len(image_files)
    print(f"[시작] 총 {total}개 이미지 처리 (회전: {args.rotate}도)")
    print(f"[입력] {input_dir.resolve()}")
    print(f"[출력] {output_dir.resolve()}")
    print("-" * 60)

    # PaddleOCR 엔진 초기화 (첫 실행 시 모델 자동 다운로드)
    print("[초기화] PaddleOCR 엔진 로딩 중... (첫 실행 시 모델 다운로드)")
    ocr_engine = PaddleOCR(lang="korean", use_textline_orientation=True)
    print("[초기화] 완료")
    print("-" * 60)

    success_count = 0
    fail_count = 0
    failed_files = []

    for idx, image_path in enumerate(image_files, start=1):
        print(f"[{idx}/{total}] 처리 중: {image_path.name} ... ", end="", flush=True)
        start_time = time.time()

        try:
            img = preprocess(image_path, rotate_angle=args.rotate)
            text = run_ocr(ocr_engine, img)

            if not text.strip():
                text = "(텍스트를 추출하지 못했습니다)"

            stem = image_path.stem
            output_file = save_result(output_dir, stem, text)
            elapsed = time.time() - start_time
            print(f"완료 ({elapsed:.1f}초) → {output_file.name}")
            success_count += 1

        except Exception as e:
            elapsed = time.time() - start_time
            print(f"실패 ({elapsed:.1f}초) - {e}")
            fail_count += 1
            failed_files.append(image_path.name)

    print("-" * 60)
    print(f"[완료] 성공: {success_count}개 / 실패: {fail_count}개 / 전체: {total}개")
    if failed_files:
        print(f"[실패 목록] {', '.join(failed_files)}")


if __name__ == "__main__":
    main()
