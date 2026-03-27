# py-ocr-tools

휴대폰으로 찍은 책 사진에서 텍스트를 추출하는 OCR 프로그램입니다.
두 가지 OCR 엔진을 지원하며, PyQt5 기반 GUI로 쉽게 사용할 수 있습니다.

## OCR 엔진 비교

| | PaddleOCR (오프라인) | Google Cloud Vision (클라우드) |
|---|---|---|
| **비용** | 완전 무료 | 월 1,000장 무료 |
| **인터넷** | 불필요 (첫 설치만 필요) | 항상 필요 |
| **한국어 인식률** | 보통 | 매우 우수 |
| **속도** | 3~5초/장 | 1~2초/장 |
| **가입 필요** | 없음 | 구글 클라우드 가입 |
| **실행 파일** | `ocr_gui.py` | `ocr_gvision_gui.py` |

> 한국어 책 사진이라면 **Google Cloud Vision**을 추천합니다.

## 프로젝트 구조

```
py-ocr-tools/
├── ocr.py                  # PaddleOCR CLI 버전
├── ocr_gui.py              # PaddleOCR GUI 버전
├── ocr_gvision_gui.py      # Google Cloud Vision GUI 버전
├── preprocess.py           # 이미지 전처리 모듈 (공통)
├── config.json.example     # 설정 파일 템플릿
├── requirements.txt        # 패키지 목록
└── guide_*.md              # 사용 가이드
```

## 설치

### 1. 저장소 클론

```bash
git clone https://github.com/trionking/py-ocr-tools.git
cd py-ocr-tools
```

### 2. 가상환경 생성 및 패키지 설치

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

### 3. 설정 파일 생성

```bash
copy config.json.example config.json
```

`config.json`에 개인 설정(인증 경로, 기본 폴더 등)을 입력합니다.
이 파일은 `.gitignore`에 포함되어 GitHub에 업로드되지 않습니다.

## 실행

### PaddleOCR GUI

```bash
python ocr_gui.py
```

### PaddleOCR CLI

```bash
python ocr.py --input ./images --output ./output --rotate 90
```

| 인자 | 필수 | 기본값 | 설명 |
|------|------|--------|------|
| `--input` | O | - | 입력 이미지 폴더 |
| `--output` | X | `./output` | 결과 저장 폴더 |
| `--rotate` | X | `90` | 시계방향 회전 각도 |

### Google Cloud Vision GUI

```bash
python ocr_gvision_gui.py
```

> Google Cloud Vision 사용 시 사전 준비가 필요합니다. 아래 "Google Cloud 설정" 섹션을 참고하세요.

## Google Cloud 설정

Google Cloud Vision API를 사용하려면 다음 단계가 필요합니다:

1. [Google Cloud Console](https://console.cloud.google.com)에서 프로젝트 생성
2. **Cloud Vision API** 활성화
3. **IAM 및 관리자** > **서비스 계정** > 서비스 계정 생성
4. 서비스 계정의 **키** 탭에서 **JSON 키 생성** > 파일 다운로드
5. `config.json`의 `google_credentials_path`에 JSON 파일 경로 입력 또는 GUI에서 직접 선택

```json
{
    "google_credentials_path": "C:/path/to/your-service-account-key.json"
}
```

> 월 1,000건까지 무료입니다. 결제 계정 연결이 필요하지만 무료 한도 내에서는 과금되지 않습니다.

## 이미지 전처리 옵션

두 프로그램 모두 동일한 전처리 모듈(`preprocess.py`)을 공유합니다.

| 옵션 | 기본값 | 설명 |
|------|--------|------|
| 그림자 제거 | ON | 손가락 그림자, 조명 불균일 제거 |
| 대비 향상 | OFF | CLAHE 알고리즘으로 글자-배경 대비 강화 |
| 그레이스케일 | OFF | 컬러 제거 |
| 노이즈 제거 | OFF | 저조도 촬영 노이즈 제거 (느림) |
| 샤프닝 | OFF | 초점이 안 맞는 사진용 |

## config.json

프로그램 종료 시 GUI 상태가 자동 저장됩니다.

```json
{
    "google_credentials_path": "",
    "default_input_dir": "",
    "default_output_dir": "./output",
    "default_rotate_angle": 90,
    "ocr_language": "korean",
    "preprocess": {
        "shadow": true,
        "denoise": false,
        "contrast": false,
        "sharpen": false,
        "grayscale": false
    }
}
```

> `config.json`은 `.gitignore`에 포함되어 있어 개인정보(인증 경로 등)가 GitHub에 올라가지 않습니다.
> `config.json.example`을 복사하여 사용하세요.

## 지원 이미지 형식

- JPG / JPEG
- PNG

## 환경 요구사항

- OS: Windows 10/11
- Python 3.10 이상
- (Google Vision) 인터넷 연결 및 Google Cloud 서비스 계정

## 바로가기 만들기 (.bat)

매번 명령어를 입력하지 않으려면 `.bat` 파일을 만들어 더블클릭으로 실행할 수 있습니다.

**PaddleOCR** (`paddle_ocr.bat`):
```bat
cd /d D:\py-ocr-tools
call venv\Scripts\activate
python ocr_gui.py
```

**Google Vision** (`google_ocr.bat`):
```bat
cd /d D:\py-ocr-tools
call venv\Scripts\activate
python ocr_gvision_gui.py
```

## 문제 해결

### PaddlePaddle 설치 오류
Visual C++ Build Tools가 필요할 수 있습니다:
https://visualstudio.microsoft.com/visual-cpp-build-tools/

### PaddleOCR 모델 다운로드 실패
방화벽/프록시 환경에서는 모델 다운로드가 실패할 수 있습니다.
PaddleOCR GitHub에서 수동 다운로드 후 `~/.paddleocr/` 에 배치하세요.

### Google Vision API 403 에러
프로젝트에 결제(Billing)가 활성화되지 않은 경우 발생합니다.
[결제 활성화 페이지](https://console.cloud.google.com/billing)에서 결제 계정을 연결하세요.

## License

MIT
