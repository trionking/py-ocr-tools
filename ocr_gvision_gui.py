"""Google Cloud Vision API GUI - PyQt5 기반 이미지 텍스트 추출 프로그램"""

import json
import sys
import os
import time
from pathlib import Path

from PyQt5.QtCore import Qt, QThread, pyqtSignal

CONFIG_PATH = Path(__file__).parent / "config.json"
from PyQt5.QtGui import QPixmap, QImage
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QFileDialog, QTextEdit, QSpinBox, QProgressBar,
    QSplitter, QGroupBox, QMessageBox, QListWidget, QCheckBox, QLineEdit,
)
import cv2
import numpy as np

from google.cloud import vision

from preprocess import load_image, rotate_image, remove_shadow, enhance_contrast, \
    denoise, sharpen, to_grayscale_bgr

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def run_gvision_ocr(client: vision.ImageAnnotatorClient, image_path: Path) -> str:
    """Google Cloud Vision API로 텍스트를 추출한다."""
    content = image_path.read_bytes()
    image = vision.Image(content=content)
    response = client.text_detection(image=image)

    if response.error.message:
        raise RuntimeError(f"Vision API 오류: {response.error.message}")

    texts = response.text_annotations
    if not texts:
        return ""
    # 첫 번째 항목이 전체 텍스트
    return texts[0].description.strip()


def preprocess_for_gvision(image_path: Path, rotate_angle: int,
                           steps: dict[str, bool]) -> Path:
    """전처리 후 임시 파일로 저장하여 경로를 반환한다.

    Google Vision API는 이미지 바이너리를 직접 전송하므로
    전처리 결과를 임시 파일로 저장한 뒤 그 파일을 전송한다.
    """
    buf = np.fromfile(str(image_path), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"이미지를 로드할 수 없습니다: {image_path}")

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

    # 임시 파일 저장
    tmp_path = image_path.parent / f"_gvision_tmp_{image_path.stem}.jpg"
    cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(str(tmp_path))
    return tmp_path


class OcrWorker(QThread):
    """백그라운드에서 Google Vision OCR 처리를 수행하는 워커 스레드"""
    progress = pyqtSignal(int, int, str)
    file_done = pyqtSignal(int, str, str, float)
    file_error = pyqtSignal(int, str, str)
    all_done = pyqtSignal(int, int)
    log = pyqtSignal(str)

    def __init__(self, image_files, output_dir, rotate_angle, auto_orient,
                 prep_steps, credentials_path):
        super().__init__()
        self.image_files = image_files
        self.output_dir = output_dir
        self.rotate_angle = rotate_angle
        self.auto_orient = auto_orient
        self.prep_steps = prep_steps
        self.credentials_path = credentials_path
        self._stop_flag = False

    def stop(self):
        self._stop_flag = True

    def run(self):
        # 인증 설정
        if self.credentials_path:
            os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = self.credentials_path
            self.log.emit(f"[인증] 서비스 계정: {Path(self.credentials_path).name}")
        else:
            self.log.emit("[인증] 기본 인증 사용 (GOOGLE_APPLICATION_CREDENTIALS 환경변수)")

        self.log.emit("[초기화] Google Cloud Vision API 클라이언트 생성 중...")
        try:
            client = vision.ImageAnnotatorClient()
        except Exception as e:
            self.log.emit(f"[오류] API 클라이언트 생성 실패: {e}")
            self.all_done.emit(0, len(self.image_files))
            return
        self.log.emit("[초기화] 완료")

        need_preprocess = any(self.prep_steps.values()) or \
            (not self.auto_orient and self.rotate_angle != 0)

        enabled = [k for k, v in self.prep_steps.items() if v]
        if enabled:
            self.log.emit(f"[전처리] {', '.join(enabled)}")

        total = len(self.image_files)
        success = 0
        fail = 0

        for idx, image_path in enumerate(self.image_files):
            if self._stop_flag:
                self.log.emit("[중단] 사용자에 의해 중단되었습니다.")
                break

            self.progress.emit(idx, total, image_path.name)
            start = time.time()
            tmp_path = None

            try:
                if need_preprocess:
                    angle = 0 if self.auto_orient else self.rotate_angle
                    tmp_path = preprocess_for_gvision(
                        image_path, angle, self.prep_steps
                    )
                    text = run_gvision_ocr(client, tmp_path)
                else:
                    text = run_gvision_ocr(client, image_path)

                if not text.strip():
                    text = "(텍스트를 추출하지 못했습니다)"

                out_file = self.output_dir / f"{image_path.stem}_result.txt"
                out_file.write_text(text, encoding="utf-8")

                elapsed = time.time() - start
                self.file_done.emit(idx, image_path.name, text, elapsed)
                success += 1

            except Exception as e:
                elapsed = time.time() - start
                self.file_error.emit(idx, image_path.name, str(e))
                fail += 1

            finally:
                if tmp_path and tmp_path.exists():
                    tmp_path.unlink()

        self.all_done.emit(success, fail)


def load_config() -> dict:
    """config.json 파일을 읽어 설정을 반환한다. 없으면 기본값."""
    defaults = {
        "google_credentials_path": "",
        "default_input_dir": "",
        "default_output_dir": "./output",
        "default_rotate_angle": 90,
        "ocr_language": "korean",
        "preprocess": {
            "shadow": True,
            "denoise": False,
            "contrast": False,
            "sharpen": False,
            "grayscale": False,
        },
    }
    if CONFIG_PATH.exists():
        try:
            with open(CONFIG_PATH, encoding="utf-8") as f:
                user = json.load(f)
            defaults.update(user)
            if "preprocess" in user:
                defaults["preprocess"].update(user["preprocess"])
        except Exception:
            pass
    return defaults


def save_config(cfg: dict):
    """설정을 config.json 파일에 저장한다."""
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=4)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Google Cloud Vision - 이미지 텍스트 추출기")
        self.setMinimumSize(1050, 750)
        self.image_files: list[Path] = []
        self.worker: OcrWorker | None = None
        self.cfg = load_config()
        self._build_ui()
        self._apply_config()

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)

        # ── Google Cloud 인증 ──
        auth_group = QGroupBox("Google Cloud 인증")
        a_layout = QHBoxLayout(auth_group)
        a_layout.addWidget(QLabel("서비스 계정 JSON:"))
        self.txt_credentials = QLineEdit()
        self.txt_credentials.setPlaceholderText(
            "서비스 계정 키 파일 경로 (비워두면 환경변수 GOOGLE_APPLICATION_CREDENTIALS 사용)"
        )
        a_layout.addWidget(self.txt_credentials, 1)
        btn_cred = QPushButton("찾아보기...")
        btn_cred.clicked.connect(self._select_credentials)
        a_layout.addWidget(btn_cred)
        root.addWidget(auth_group)

        # ── 폴더 / 회전 ──
        folder_group = QGroupBox("폴더 / 회전")
        f_layout = QHBoxLayout(folder_group)

        f_layout.addWidget(QLabel("입력:"))
        self.lbl_input = QLabel("(선택하세요)")
        self.lbl_input.setMinimumWidth(180)
        f_layout.addWidget(self.lbl_input, 1)
        btn_input = QPushButton("찾아보기...")
        btn_input.clicked.connect(self._select_input)
        f_layout.addWidget(btn_input)

        f_layout.addSpacing(10)

        f_layout.addWidget(QLabel("출력:"))
        self.lbl_output = QLabel("(선택하세요)")
        self.lbl_output.setMinimumWidth(180)
        f_layout.addWidget(self.lbl_output, 1)
        btn_output = QPushButton("찾아보기...")
        btn_output.clicked.connect(self._select_output)
        f_layout.addWidget(btn_output)

        f_layout.addSpacing(10)

        f_layout.addWidget(QLabel("회전(°):"))
        self.spin_rotate = QSpinBox()
        self.spin_rotate.setRange(0, 360)
        self.spin_rotate.setSingleStep(90)
        self.spin_rotate.setValue(90)
        f_layout.addWidget(self.spin_rotate)

        root.addWidget(folder_group)

        # ── 전처리 옵션 ──
        prep_group = QGroupBox("전처리 옵션")
        p_layout = QHBoxLayout(prep_group)

        self.chk_shadow = QCheckBox("그림자 제거")
        self.chk_shadow.setChecked(True)
        self.chk_shadow.setToolTip("조명 불균일/손가락 그림자 제거")
        p_layout.addWidget(self.chk_shadow)

        self.chk_contrast = QCheckBox("대비 향상")
        self.chk_contrast.setChecked(False)
        self.chk_contrast.setToolTip("CLAHE 대비 향상")
        p_layout.addWidget(self.chk_contrast)

        self.chk_grayscale = QCheckBox("그레이스케일")
        self.chk_grayscale.setChecked(False)
        self.chk_grayscale.setToolTip("컬러 제거")
        p_layout.addWidget(self.chk_grayscale)

        self.chk_denoise = QCheckBox("노이즈 제거")
        self.chk_denoise.setChecked(False)
        self.chk_denoise.setToolTip("촬영 노이즈 제거 (느림)")
        p_layout.addWidget(self.chk_denoise)

        self.chk_sharpen = QCheckBox("샤프닝")
        self.chk_sharpen.setChecked(False)
        self.chk_sharpen.setToolTip("흐릿한 텍스트 선명하게")
        p_layout.addWidget(self.chk_sharpen)

        root.addWidget(prep_group)

        # ── 3분할: 파일목록 | 미리보기 | 결과 ──
        splitter = QSplitter(Qt.Horizontal)

        file_group = QGroupBox("이미지 파일 목록")
        file_layout = QVBoxLayout(file_group)
        self.file_list = QListWidget()
        self.file_list.currentRowChanged.connect(self._on_file_selected)
        file_layout.addWidget(self.file_list)
        splitter.addWidget(file_group)

        preview_group = QGroupBox("이미지 미리보기")
        preview_layout = QVBoxLayout(preview_group)
        self.lbl_preview = QLabel("이미지를 선택하세요")
        self.lbl_preview.setAlignment(Qt.AlignCenter)
        self.lbl_preview.setStyleSheet("background-color: #f0f0f0;")
        self.lbl_preview.setMinimumSize(300, 300)
        preview_layout.addWidget(self.lbl_preview)
        splitter.addWidget(preview_group)

        result_group = QGroupBox("OCR 결과")
        result_layout = QVBoxLayout(result_group)
        self.txt_result = QTextEdit()
        self.txt_result.setReadOnly(True)
        result_layout.addWidget(self.txt_result)
        splitter.addWidget(result_group)

        splitter.setSizes([200, 400, 400])
        root.addWidget(splitter, 1)

        # ── 진행 + 버튼 ──
        bottom = QHBoxLayout()

        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)
        bottom.addWidget(self.progress_bar, 1)

        self.lbl_status = QLabel("대기 중")
        self.lbl_status.setMinimumWidth(200)
        bottom.addWidget(self.lbl_status)

        self.btn_start = QPushButton("OCR 시작")
        self.btn_start.setMinimumWidth(120)
        self.btn_start.setStyleSheet("font-weight: bold;")
        self.btn_start.clicked.connect(self._start_ocr)
        bottom.addWidget(self.btn_start)

        self.btn_stop = QPushButton("중단")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self._stop_ocr)
        bottom.addWidget(self.btn_stop)

        root.addLayout(bottom)

        # ── 로그 ──
        log_group = QGroupBox("로그")
        log_layout = QVBoxLayout(log_group)
        self.txt_log = QTextEdit()
        self.txt_log.setReadOnly(True)
        self.txt_log.setMaximumHeight(120)
        log_layout.addWidget(self.txt_log)
        root.addWidget(log_group)

        self.results: dict[str, str] = {}

    def _get_prep_steps(self) -> dict[str, bool]:
        return {
            "shadow": self.chk_shadow.isChecked(),
            "denoise": self.chk_denoise.isChecked(),
            "contrast": self.chk_contrast.isChecked(),
            "sharpen": self.chk_sharpen.isChecked(),
            "grayscale": self.chk_grayscale.isChecked(),
        }

    # ── 설정 저장/복원 ──
    def _apply_config(self):
        """config.json의 값을 GUI에 반영한다."""
        if self.cfg.get("google_credentials_path"):
            self.txt_credentials.setText(self.cfg["google_credentials_path"])
        if self.cfg.get("default_input_dir"):
            input_dir = Path(self.cfg["default_input_dir"])
            if input_dir.exists():
                self.lbl_input.setText(str(input_dir))
                self._load_file_list(input_dir)
        if self.cfg.get("default_output_dir"):
            self.lbl_output.setText(self.cfg["default_output_dir"])
        self.spin_rotate.setValue(self.cfg.get("default_rotate_angle", 90))

        prep = self.cfg.get("preprocess", {})
        self.chk_shadow.setChecked(prep.get("shadow", True))
        self.chk_contrast.setChecked(prep.get("contrast", False))
        self.chk_grayscale.setChecked(prep.get("grayscale", False))
        self.chk_denoise.setChecked(prep.get("denoise", False))
        self.chk_sharpen.setChecked(prep.get("sharpen", False))

    def _save_config(self):
        """현재 GUI 상태를 config.json에 저장한다."""
        self.cfg["google_credentials_path"] = self.txt_credentials.text().strip()
        input_text = self.lbl_input.text()
        self.cfg["default_input_dir"] = "" if input_text == "(선택하세요)" else input_text
        output_text = self.lbl_output.text()
        self.cfg["default_output_dir"] = "" if output_text == "(선택하세요)" else output_text
        self.cfg["default_rotate_angle"] = self.spin_rotate.value()
        self.cfg["preprocess"] = self._get_prep_steps()
        save_config(self.cfg)

    def closeEvent(self, event):
        self._save_config()
        super().closeEvent(event)

    # ── 파일/폴더 선택 ──
    def _select_credentials(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "서비스 계정 JSON 선택", "", "JSON files (*.json)"
        )
        if path:
            self.txt_credentials.setText(path)

    def _select_input(self):
        folder = QFileDialog.getExistingDirectory(self, "입력 폴더 선택")
        if not folder:
            return
        self.lbl_input.setText(folder)
        self._load_file_list(Path(folder))

    def _select_output(self):
        folder = QFileDialog.getExistingDirectory(self, "출력 폴더 선택")
        if folder:
            self.lbl_output.setText(folder)

    def _load_file_list(self, input_dir: Path):
        self.file_list.clear()
        self.image_files.clear()
        self.results.clear()
        for f in sorted(input_dir.iterdir()):
            if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS:
                self.image_files.append(f)
                self.file_list.addItem(f.name)
        self._log(f"[파일] {len(self.image_files)}개 이미지 발견: {input_dir}")

    # ── 미리보기 ──
    def _on_file_selected(self, row):
        if row < 0 or row >= len(self.image_files):
            return
        path = self.image_files[row]

        try:
            img = load_image(path)
            img = rotate_image(img, self.spin_rotate.value())
            self._show_preview(img)
        except Exception:
            self.lbl_preview.setText("미리보기 실패")

        if path.name in self.results:
            self.txt_result.setPlainText(self.results[path.name])
        else:
            self.txt_result.setPlainText("")

    def _show_preview(self, img: np.ndarray):
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, w * ch, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qimg)
        scaled = pixmap.scaled(
            self.lbl_preview.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        self.lbl_preview.setPixmap(scaled)

    # ── OCR 시작 / 중단 ──
    def _start_ocr(self):
        if not self.image_files:
            QMessageBox.warning(self, "경고", "입력 폴더를 먼저 선택하세요.")
            return

        output_text = self.lbl_output.text()
        if output_text == "(선택하세요)":
            QMessageBox.warning(self, "경고", "출력 폴더를 선택하세요.")
            return

        cred_path = self.txt_credentials.text().strip()
        if cred_path and not Path(cred_path).exists():
            QMessageBox.warning(self, "경고", f"인증 파일을 찾을 수 없습니다:\n{cred_path}")
            return

        output_dir = Path(output_text)
        output_dir.mkdir(parents=True, exist_ok=True)

        self.results.clear()
        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.progress_bar.setMaximum(len(self.image_files))
        self.progress_bar.setValue(0)

        self.worker = OcrWorker(
            self.image_files, output_dir,
            self.spin_rotate.value(),
            False,
            self._get_prep_steps(),
            cred_path if cred_path else None,
        )
        self.worker.progress.connect(self._on_progress)
        self.worker.file_done.connect(self._on_file_done)
        self.worker.file_error.connect(self._on_file_error)
        self.worker.all_done.connect(self._on_all_done)
        self.worker.log.connect(self._log)
        self.worker.start()

    def _stop_ocr(self):
        if self.worker:
            self.worker.stop()

    # ── 워커 시그널 핸들러 ──
    def _on_progress(self, idx, total, filename):
        self.lbl_status.setText(f"[{idx + 1}/{total}] {filename}")

    def _on_file_done(self, idx, filename, text, elapsed):
        self.progress_bar.setValue(idx + 1)
        self.results[filename] = text
        self._log(f"[완료] {filename} ({elapsed:.1f}초)")

        if self.file_list.currentRow() == idx:
            self.txt_result.setPlainText(text)

        item = self.file_list.item(idx)
        if item:
            item.setText(f"v {filename}")

    def _on_file_error(self, idx, filename, error_msg):
        self.progress_bar.setValue(idx + 1)
        self._log(f"[실패] {filename} - {error_msg}")
        item = self.file_list.item(idx)
        if item:
            item.setText(f"x {filename}")

    def _on_all_done(self, success, fail):
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.lbl_status.setText(f"완료 - 성공: {success} / 실패: {fail}")
        self._log(f"[완료] 성공: {success}개 / 실패: {fail}개")
        QMessageBox.information(
            self, "처리 완료",
            f"성공: {success}개\n실패: {fail}개\n\n결과 저장: {self.lbl_output.text()}"
        )

    def _log(self, msg):
        self.txt_log.append(msg)


def main():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
