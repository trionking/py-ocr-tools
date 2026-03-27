"""PaddleOCR GUI - PyQt5 기반 이미지 텍스트 추출 프로그램"""

import sys
import time
from pathlib import Path

from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QPixmap, QImage
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QFileDialog, QTextEdit, QSpinBox, QProgressBar,
    QSplitter, QGroupBox, QMessageBox, QListWidget, QCheckBox,
)
import cv2
import numpy as np

from paddleocr import PaddleOCR
from preprocess import preprocess, load_image, rotate_image

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png"}


class OcrWorker(QThread):
    """백그라운드에서 OCR 처리를 수행하는 워커 스레드"""
    progress = pyqtSignal(int, int, str)
    file_done = pyqtSignal(int, str, str, float)
    file_error = pyqtSignal(int, str, str)
    all_done = pyqtSignal(int, int)
    log = pyqtSignal(str)

    def __init__(self, image_files, output_dir, rotate_angle, auto_orient, prep_steps):
        super().__init__()
        self.image_files = image_files
        self.output_dir = output_dir
        self.rotate_angle = rotate_angle
        self.auto_orient = auto_orient
        self.prep_steps = prep_steps
        self._stop_flag = False

    def stop(self):
        self._stop_flag = True

    def run(self):
        self.log.emit("[초기화] PaddleOCR 엔진 로딩 중... (첫 실행 시 모델 다운로드)")
        if self.auto_orient:
            self.log.emit("[설정] 문서 방향 자동 감지 ON")
        else:
            self.log.emit(f"[설정] 수동 회전 {self.rotate_angle}°")

        enabled = [k for k, v in self.prep_steps.items() if v]
        self.log.emit(f"[전처리] {', '.join(enabled) if enabled else '없음'}")

        ocr_engine = PaddleOCR(
            lang="korean",
            use_textline_orientation=True,
            use_doc_orientation_classify=self.auto_orient,
        )
        self.log.emit("[초기화] 완료")

        total = len(self.image_files)
        success = 0
        fail = 0

        for idx, image_path in enumerate(self.image_files):
            if self._stop_flag:
                self.log.emit("[중단] 사용자에 의해 중단되었습니다.")
                break

            self.progress.emit(idx, total, image_path.name)
            start = time.time()

            try:
                angle = 0 if self.auto_orient else self.rotate_angle
                img = preprocess(image_path, rotate_angle=angle, steps=self.prep_steps)
                lines = []
                for result in ocr_engine.predict(img):
                    for text, score in zip(result["rec_texts"], result["rec_scores"]):
                        lines.append(f"{text}\t(confidence: {score:.4f})")
                text = "\n".join(lines) if lines else "(텍스트를 추출하지 못했습니다)"

                out_file = self.output_dir / f"{image_path.stem}_result.txt"
                out_file.write_text(text, encoding="utf-8")

                elapsed = time.time() - start
                self.file_done.emit(idx, image_path.name, text, elapsed)
                success += 1

            except Exception as e:
                elapsed = time.time() - start
                self.file_error.emit(idx, image_path.name, str(e))
                fail += 1

        self.all_done.emit(success, fail)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("PaddleOCR 이미지 텍스트 추출기")
        self.setMinimumSize(1050, 750)
        self.image_files: list[Path] = []
        self.worker: OcrWorker | None = None
        self._build_ui()

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)

        # ── 상단: 폴더 설정 ──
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

        self.chk_auto_orient = QCheckBox("방향 자동 감지")
        self.chk_auto_orient.setToolTip(
            "PaddleOCR이 문서 방향을 자동 판별합니다.\n수동 회전 설정은 무시됩니다."
        )
        self.chk_auto_orient.toggled.connect(
            lambda checked: self.spin_rotate.setEnabled(not checked)
        )
        f_layout.addWidget(self.chk_auto_orient)

        root.addWidget(folder_group)

        # ── 전처리 옵션 ──
        prep_group = QGroupBox("전처리 옵션 (책 사진 촬영용)")
        p_layout = QHBoxLayout(prep_group)

        self.chk_shadow = QCheckBox("그림자 제거")
        self.chk_shadow.setChecked(True)
        self.chk_shadow.setToolTip("조명 불균일/손가락 그림자 제거 (책 사진에 효과적)")
        p_layout.addWidget(self.chk_shadow)

        self.chk_contrast = QCheckBox("대비 향상")
        self.chk_contrast.setChecked(True)
        self.chk_contrast.setToolTip("CLAHE 알고리즘으로 글자와 배경의 대비를 높임")
        p_layout.addWidget(self.chk_contrast)

        self.chk_grayscale = QCheckBox("그레이스케일")
        self.chk_grayscale.setChecked(True)
        self.chk_grayscale.setToolTip("컬러를 제거하여 텍스트 인식에 집중")
        p_layout.addWidget(self.chk_grayscale)

        self.chk_denoise = QCheckBox("노이즈 제거")
        self.chk_denoise.setChecked(False)
        self.chk_denoise.setToolTip("촬영 노이즈 제거 (처리 속도가 느려짐)")
        p_layout.addWidget(self.chk_denoise)

        self.chk_sharpen = QCheckBox("샤프닝")
        self.chk_sharpen.setChecked(False)
        self.chk_sharpen.setToolTip("흐릿한 텍스트를 선명하게 (초점이 맞지 않은 사진에 사용)")
        p_layout.addWidget(self.chk_sharpen)

        root.addWidget(prep_group)

        # ── 중간: 3분할 ──
        splitter = QSplitter(Qt.Horizontal)

        # 파일 목록
        file_group = QGroupBox("이미지 파일 목록")
        file_layout = QVBoxLayout(file_group)
        self.file_list = QListWidget()
        self.file_list.currentRowChanged.connect(self._on_file_selected)
        file_layout.addWidget(self.file_list)
        splitter.addWidget(file_group)

        # 이미지 미리보기
        preview_group = QGroupBox("이미지 미리보기")
        preview_layout = QVBoxLayout(preview_group)
        self.lbl_preview = QLabel("이미지를 선택하세요")
        self.lbl_preview.setAlignment(Qt.AlignCenter)
        self.lbl_preview.setStyleSheet("background-color: #f0f0f0;")
        self.lbl_preview.setMinimumSize(300, 300)
        preview_layout.addWidget(self.lbl_preview)
        splitter.addWidget(preview_group)

        # OCR 결과
        result_group = QGroupBox("OCR 결과")
        result_layout = QVBoxLayout(result_group)
        self.txt_result = QTextEdit()
        self.txt_result.setReadOnly(True)
        result_layout.addWidget(self.txt_result)
        splitter.addWidget(result_group)

        splitter.setSizes([200, 400, 400])
        root.addWidget(splitter, 1)

        # ── 하단: 진행 + 버튼 ──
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

    # ── 폴더 선택 ──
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

    # ── 파일 선택 시 미리보기 ──
    def _on_file_selected(self, row):
        if row < 0 or row >= len(self.image_files):
            return
        path = self.image_files[row]

        try:
            img = load_image(path)
            if not self.chk_auto_orient.isChecked():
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
            self.chk_auto_orient.isChecked(),
            self._get_prep_steps(),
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
