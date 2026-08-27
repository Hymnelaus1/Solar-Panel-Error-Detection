# -*- coding: utf-8 -*-
"""
Label Review — a desktop app under your (the maintainer's) control.

The web demo (webapp_demo.py) is for visitors; this tool is FOR YOU: the
model auto-labels images first, and you go through each image reviewing
and fixing missing/wrong boxes. Every image you approve is written to a
YOLO-format label file — over time this builds an accumulating training
dataset (see model_train.py / retraining via the Kaggle notebook).

Usage:
  python label_review.py
  (File > Open Folder for the image folder, File > Load Model for pv_anomaly_yolo11s.pt)

Shortcuts:
  Drag                  : draw a new box (with the selected class)
  Click                 : select a box
  Drag a handle         : resize the selected box
  Delete/Backspace      : delete the selected box
  1-9                   : change the selected box's class (also sets the "active class")
  ← / →                 : previous / next image
"""
import json
import os
import sys

import cv2
from PySide6.QtCore import Qt, QRectF, Signal
from PySide6.QtGui import QPixmap, QPainter, QPen, QColor, QIcon, QKeySequence, QShortcut, QFont
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QListWidget,
    QPushButton, QLabel, QFileDialog, QSlider, QMessageBox, QStatusBar,
)

CLASSES = [
    "MultiByPassed", "MultiDiode", "MultiHotSpot", "SingleByPassed", "SingleDiode",
    "SingleHotSpot", "StringOpenCircuit", "StringReversedPolarity", "Shadow",
]
CLASS_COLORS = [
    QColor(230, 70, 70), QColor(240, 150, 40), QColor(190, 90, 220), QColor(70, 140, 230),
    QColor(210, 60, 60), QColor(40, 180, 190), QColor(60, 190, 100), QColor(230, 100, 170),
    QColor(150, 150, 150),
]
IMG_EXTS = (".jpg", ".jpeg", ".png", ".tif", ".tiff")
STATE_FILE = ".label_review_state.json"
HANDLE_SIZE = 6


def build_app_icon():
    """Draws a simple flat icon (a panel grid with one highlighted cell) instead of
    shipping a binary asset -- keeps the repo dependency-free for something this small."""
    pm = QPixmap(64, 64)
    pm.fill(QColor(22, 26, 40))
    p = QPainter(pm)
    p.setPen(QPen(QColor(225, 225, 230), 2))
    p.drawRect(4, 4, 56, 56)
    for i in (1, 2):
        p.drawLine(4 + i * 56 // 3, 4, 4 + i * 56 // 3, 60)
        p.drawLine(4, 4 + i * 56 // 3, 60, 4 + i * 56 // 3)
    cell = 56 // 3
    p.fillRect(QRectF(4 + 2 * cell + 2, 4 + 2, cell - 3, cell - 3), QColor(230, 70, 70))
    p.end()
    return QIcon(pm)


def to_white_hot_bgr(img_bgr):
    """Converts any BGR/colored-thermal-palette image to white-hot 3-channel uint8 for YOLO.
    The model is trained on white-hot imagery; auto-labeling directly on a colored palette
    (Ironbow, Rainbow, etc.) gives poor/missing detections. The canvas still displays the
    original image -- only the array handed to the model is converted."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def labels_dir_for(images_dir):
    if os.path.basename(os.path.normpath(images_dir)).lower() == "images":
        d = os.path.join(os.path.dirname(os.path.normpath(images_dir)), "labels")
        os.makedirs(d, exist_ok=True)
        return d
    return images_dir


def label_path_for(img_path, lbl_dir):
    base = os.path.splitext(os.path.basename(img_path))[0]
    return os.path.join(lbl_dir, base + ".txt")


def read_yolo_txt(path):
    boxes = []
    if not os.path.exists(path):
        return boxes
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 5:
                continue
            cls, cx, cy, w, h = parts[:5]
            boxes.append({"cls": int(cls), "cx": float(cx), "cy": float(cy),
                         "w": float(w), "h": float(h), "conf": None})
    return boxes


def write_yolo_txt(path, boxes):
    with open(path, "w", encoding="utf-8") as f:
        for b in boxes:
            f.write(f'{b["cls"]} {b["cx"]:.6f} {b["cy"]:.6f} {b["w"]:.6f} {b["h"]:.6f}\n')


class Canvas(QWidget):
    boxSelected = Signal(int)
    boxesChanged = Signal()

    def __init__(self):
        super().__init__()
        self.setMinimumSize(520, 420)
        self.setFocusPolicy(Qt.StrongFocus)
        self.pixmap = None
        self.img_w = self.img_h = 1
        self.boxes = []
        self.selected = -1
        self.current_class = 0
        self._drag_start = None
        self._drag_rect = None
        self._resize_handle = None
        self._resize_rect = None

    def set_image(self, path):
        self.pixmap = QPixmap(path)
        self.img_w = max(self.pixmap.width(), 1)
        self.img_h = max(self.pixmap.height(), 1)
        self.selected = -1
        self.update()

    def set_boxes(self, boxes):
        self.boxes = boxes
        self.selected = -1
        self.update()

    def _fit(self):
        if not self.pixmap:
            return 0.0, 0.0, 1.0, 1.0
        ww, wh = max(self.width(), 1), max(self.height(), 1)
        scale = min(ww / self.img_w, wh / self.img_h)
        dw, dh = self.img_w * scale, self.img_h * scale
        return (ww - dw) / 2, (wh - dh) / 2, dw, dh

    def _to_px(self, b):
        ox, oy, dw, dh = self._fit()
        cx, cy = ox + b["cx"] * dw, oy + b["cy"] * dh
        w, h = b["w"] * dw, b["h"] * dh
        return QRectF(cx - w / 2, cy - h / 2, w, h)

    def _to_norm(self, x, y):
        ox, oy, dw, dh = self._fit()
        nx = (x - ox) / dw if dw else 0.0
        ny = (y - oy) / dh if dh else 0.0
        return max(0.0, min(1.0, nx)), max(0.0, min(1.0, ny))

    def _handles_for(self, rect):
        x1, y1, x2, y2 = rect.left(), rect.top(), rect.right(), rect.bottom()
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        return {
            "tl": (x1, y1), "tr": (x2, y1), "bl": (x1, y2), "br": (x2, y2),
            "t": (mx, y1), "b": (mx, y2), "l": (x1, my), "r": (x2, my),
        }

    def _handle_at(self, x, y):
        if not (0 <= self.selected < len(self.boxes)):
            return None
        rect = self._to_px(self.boxes[self.selected])
        for name, (hx, hy) in self._handles_for(rect).items():
            if abs(x - hx) <= HANDLE_SIZE and abs(y - hy) <= HANDLE_SIZE:
                return name
        return None

    def paintEvent(self, ev):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(24, 24, 28))
        if self.pixmap:
            ox, oy, dw, dh = self._fit()
            p.drawPixmap(QRectF(ox, oy, dw, dh), self.pixmap,
                        QRectF(0, 0, self.img_w, self.img_h))
        for i, b in enumerate(self.boxes):
            rect = self._resize_rect if (i == self.selected and self._resize_rect) else self._to_px(b)
            color = CLASS_COLORS[b["cls"] % len(CLASS_COLORS)]
            p.setPen(QPen(color, 3 if i == self.selected else 2))
            p.drawRect(rect)
            label = CLASSES[b["cls"]] if 0 <= b["cls"] < len(CLASSES) else str(b["cls"])
            if b.get("conf") is not None:
                label += f' {b["conf"]:.2f}'
            p.drawText(rect.topLeft().toPoint().x() + 2, max(int(rect.top()) - 4, 10), label)
            if i == self.selected:
                p.setPen(QPen(QColor(255, 255, 255), 1))
                p.setBrush(color)
                for hx, hy in self._handles_for(rect).values():
                    p.drawRect(QRectF(hx - HANDLE_SIZE / 2, hy - HANDLE_SIZE / 2, HANDLE_SIZE, HANDLE_SIZE))
                p.setBrush(Qt.NoBrush)
        if self._drag_rect:
            p.setPen(QPen(QColor(255, 255, 255), 1, Qt.DashLine))
            p.drawRect(self._drag_rect)
        p.end()

    def mousePressEvent(self, ev):
        pos = ev.position()
        x, y = pos.x(), pos.y()

        handle = self._handle_at(x, y)
        if handle:
            self._resize_handle = handle
            self._resize_rect = self._to_px(self.boxes[self.selected])
            return

        hit, best_area = -1, None
        for i, b in enumerate(self.boxes):
            r = self._to_px(b)
            if r.contains(x, y):
                area = r.width() * r.height()
                if best_area is None or area < best_area:
                    best_area, hit = area, i
        if hit >= 0:
            self.selected = hit
            self.boxSelected.emit(hit)
            self.update()
        else:
            self.selected = -1
            self._drag_start = (x, y)

    def mouseMoveEvent(self, ev):
        pos = ev.position()
        if self._resize_handle:
            r = self._resize_rect
            x1, y1, x2, y2 = r.left(), r.top(), r.right(), r.bottom()
            h = self._resize_handle
            if "l" in h:
                x1 = pos.x()
            if "r" in h:
                x2 = pos.x()
            if "t" in h:
                y1 = pos.y()
            if "b" in h:
                y2 = pos.y()
            self._resize_rect = QRectF(min(x1, x2), min(y1, y2), abs(x2 - x1), abs(y2 - y1))
            self.update()
        elif self._drag_start:
            x0, y0 = self._drag_start
            self._drag_rect = QRectF(min(x0, pos.x()), min(y0, pos.y()),
                                     abs(pos.x() - x0), abs(pos.y() - y0))
            self.update()

    def mouseReleaseEvent(self, ev):
        if self._resize_handle:
            if self._resize_rect.width() > 5 and self._resize_rect.height() > 5:
                nx1, ny1 = self._to_norm(self._resize_rect.left(), self._resize_rect.top())
                nx2, ny2 = self._to_norm(self._resize_rect.right(), self._resize_rect.bottom())
                b = self.boxes[self.selected]
                b["cx"], b["cy"] = (nx1 + nx2) / 2, (ny1 + ny2) / 2
                b["w"], b["h"] = abs(nx2 - nx1), abs(ny2 - ny1)
                self.boxesChanged.emit()
            self._resize_handle, self._resize_rect = None, None
            self.update()
            return

        if self._drag_start and self._drag_rect and \
           self._drag_rect.width() > 5 and self._drag_rect.height() > 5:
            nx1, ny1 = self._to_norm(self._drag_rect.left(), self._drag_rect.top())
            nx2, ny2 = self._to_norm(self._drag_rect.right(), self._drag_rect.bottom())
            cx, cy, w, h = (nx1 + nx2) / 2, (ny1 + ny2) / 2, abs(nx2 - nx1), abs(ny2 - ny1)
            if w > 0.004 and h > 0.004:
                self.boxes.append({"cls": self.current_class, "cx": cx, "cy": cy,
                                   "w": w, "h": h, "conf": None})
                self.selected = len(self.boxes) - 1
                self.boxesChanged.emit()
        self._drag_start, self._drag_rect = None, None
        self.update()

    def keyPressEvent(self, ev):
        if ev.key() in (Qt.Key_Delete, Qt.Key_Backspace) and self.selected >= 0:
            del self.boxes[self.selected]
            self.selected = -1
            self.boxesChanged.emit()
            self.update()
        elif Qt.Key_1 <= ev.key() <= Qt.Key_9:
            idx = ev.key() - Qt.Key_1
            if idx < len(CLASSES):
                self.current_class = idx
                if self.selected >= 0:
                    self.boxes[self.selected]["cls"] = idx
                    self.boxesChanged.emit()
                    self.update()
        else:
            super().keyPressEvent(ev)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Label Review — Solar Panel Anomaly Detection")
        self.setWindowIcon(build_app_icon())
        self.resize(1150, 760)

        self.model = None
        self.images_dir = None
        self.labels_dir = None
        self.files = []
        self.index = -1
        self.review_state = {}

        self.canvas = Canvas()
        self.canvas.boxSelected.connect(self._on_box_selected)
        self.canvas.boxesChanged.connect(self._refresh_list)

        self.list_widget = QListWidget()
        self.list_widget.currentRowChanged.connect(self._on_list_row)

        legend_box = QWidget()
        legend_grid = QGridLayout(legend_box)
        legend_grid.setContentsMargins(0, 0, 0, 0)
        legend_grid.setHorizontalSpacing(6)
        legend_grid.setVerticalSpacing(2)
        for i, name in enumerate(CLASSES):
            swatch = QLabel()
            swatch.setFixedSize(12, 12)
            c = CLASS_COLORS[i]
            swatch.setStyleSheet(
                f"background-color: rgb({c.red()},{c.green()},{c.blue()}); border: 1px solid #555;")
            text = QLabel(f"{i + 1}: {name}")
            text.setStyleSheet("font-size: 11px;")
            legend_grid.addWidget(swatch, i % 5, (i // 5) * 2)
            legend_grid.addWidget(text, i % 5, (i // 5) * 2 + 1)

        self.output_label = QLabel("Output folder: (default — a 'labels' folder next to your images)")
        self.output_label.setWordWrap(True)
        self.output_label.setStyleSheet("color: #aaa; font-size: 11px;")
        btn_output = QPushButton("Change Output Folder...")
        btn_output.clicked.connect(lambda: self.set_output_folder())

        self.conf_label = QLabel("Auto-label confidence threshold: 0.20")
        self.conf_slider = QSlider(Qt.Horizontal)
        self.conf_slider.setRange(10, 90)
        self.conf_slider.setValue(20)
        self.conf_slider.valueChanged.connect(
            lambda v: self.conf_label.setText(f"Auto-label confidence threshold: {v/100:.2f}"))

        self.progress_label = QLabel("No folder open")
        self.hint_label = QLabel(
            "Drag: new box · Click: select · Drag handle: resize\nDel: delete · 1-9: class · ←/→: navigate")
        self.hint_label.setStyleSheet("color: #888;")

        btn_prev = QPushButton("← Previous")
        btn_next = QPushButton("Next →")
        btn_save_next = QPushButton("Approve and Next")
        btn_save_next.setStyleSheet("font-weight: bold;")
        btn_prev.clicked.connect(self.prev_image)
        btn_next.clicked.connect(self.next_image)
        btn_save_next.clicked.connect(self.approve_and_next)

        right = QVBoxLayout()
        right.addWidget(QLabel("Detected Boxes"))
        right.addWidget(self.list_widget, 1)
        right.addWidget(QLabel("Legend (press 1-9 to assign)"))
        right.addWidget(legend_box)
        right.addWidget(self.output_label)
        right.addWidget(btn_output)
        right.addWidget(self.conf_label)
        right.addWidget(self.conf_slider)
        nav = QHBoxLayout()
        nav.addWidget(btn_prev)
        nav.addWidget(btn_next)
        right.addLayout(nav)
        right.addWidget(btn_save_next)
        right.addWidget(self.progress_label)
        right.addWidget(self.hint_label)
        right_w = QWidget()
        right_w.setLayout(right)
        right_w.setFixedWidth(320)

        central = QWidget()
        layout = QHBoxLayout(central)
        layout.addWidget(self.canvas, 1)
        layout.addWidget(right_w)
        self.setCentralWidget(central)

        self.setStatusBar(QStatusBar())

        menu = self.menuBar().addMenu("File")
        act_open = menu.addAction("Open Folder...")
        act_open.triggered.connect(lambda: self.open_folder())
        act_model = menu.addAction("Load Model...")
        act_model.triggered.connect(lambda: self.load_model())
        act_output = menu.addAction("Set Output Folder...")
        act_output.triggered.connect(lambda: self.set_output_folder())
        menu.addSeparator()
        act_convert = menu.addAction("Convert Folder to White-Hot...")
        act_convert.triggered.connect(self.convert_folder_to_white_hot)
        menu.addSeparator()
        menu.addAction("Exit", self.close)

        QShortcut(QKeySequence(Qt.Key_Left), self, activated=self.prev_image)
        QShortcut(QKeySequence(Qt.Key_Right), self, activated=self.next_image)

    # ------------------------------------------------------------ model/folder
    def load_model(self, path=None):
        if path is None:
            path, _ = QFileDialog.getOpenFileName(self, "Select YOLO model (.pt)", "", "PyTorch (*.pt)")
        if not path:
            return
        from ultralytics import YOLO  # lazy import
        self.model = YOLO(path)
        self.statusBar().showMessage(f"Model loaded: {os.path.basename(path)}", 5000)

    def open_folder(self, path=None):
        if path is None:
            path = QFileDialog.getExistingDirectory(self, "Select image folder")
        if not path:
            return
        self.images_dir = path
        self.labels_dir = labels_dir_for(path)
        self.output_label.setText(f"Output folder: {self.labels_dir}")
        self.files = sorted(
            os.path.join(path, f) for f in os.listdir(path) if f.lower().endswith(IMG_EXTS))
        if not self.files:
            QMessageBox.warning(self, "Warning", "No images found in this folder.")
            return
        self._load_state()
        self.load_image(0)

    def set_output_folder(self, path=None):
        if path is None:
            path = QFileDialog.getExistingDirectory(
                self, "Select output folder for the labeled dataset", self.labels_dir or "")
        if not path:
            return
        self.labels_dir = path
        os.makedirs(self.labels_dir, exist_ok=True)
        self.output_label.setText(f"Output folder: {self.labels_dir}")
        self.statusBar().showMessage(f"Labels will be written to: {path}", 5000)

    def convert_folder_to_white_hot(self):
        """Batch-converts every image in a folder to white-hot on disk (same filenames, so
        it can be opened directly afterward) instead of converting per-image at label time."""
        src = QFileDialog.getExistingDirectory(self, "Select folder of colored thermal images to convert")
        if not src:
            return
        dst = QFileDialog.getExistingDirectory(self, "Select output folder for the white-hot copies")
        if not dst:
            return
        if os.path.normcase(os.path.normpath(src)) == os.path.normcase(os.path.normpath(dst)):
            QMessageBox.warning(self, "Warning", "Pick a different output folder than the source.")
            return

        files = [f for f in os.listdir(src) if f.lower().endswith(IMG_EXTS)]
        if not files:
            QMessageBox.warning(self, "Warning", "No images found in that folder.")
            return

        os.makedirs(dst, exist_ok=True)
        for i, fname in enumerate(files, 1):
            img = cv2.imread(os.path.join(src, fname), cv2.IMREAD_COLOR)
            if img is None:
                continue
            cv2.imwrite(os.path.join(dst, fname), to_white_hot_bgr(img))
            if i % 20 == 0:
                self.statusBar().showMessage(f"Converting... {i}/{len(files)}")
                QApplication.processEvents()

        self.statusBar().showMessage(f"Converted {len(files)} images to white-hot: {dst}", 8000)
        if QMessageBox.question(self, "Done", f"Converted {len(files)} images.\nOpen {dst} now?") == \
                QMessageBox.StandardButton.Yes:
            self.open_folder(dst)

    def _state_path(self):
        return os.path.join(self.images_dir, STATE_FILE)

    def _load_state(self):
        p = self._state_path()
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                self.review_state = json.load(f).get("reviewed", {})
        else:
            self.review_state = {}

    def _save_state(self):
        with open(self._state_path(), "w", encoding="utf-8") as f:
            json.dump({"reviewed": self.review_state}, f, ensure_ascii=False, indent=2)

    # ------------------------------------------------------------ navigation
    def load_image(self, i):
        if not (0 <= i < len(self.files)):
            return
        self.index = i
        path = self.files[i]
        self.canvas.set_image(path)

        lp = label_path_for(path, self.labels_dir)
        if not os.path.exists(lp):
            self._auto_label(path, lp)
        boxes = read_yolo_txt(lp)
        self.canvas.set_boxes(boxes)
        self._refresh_list()
        self._update_progress()
        self.statusBar().showMessage(os.path.basename(path))

    def _auto_label(self, img_path, label_path):
        if self.model is None:
            return
        conf = self.conf_slider.value() / 100
        img = cv2.imread(img_path, cv2.IMREAD_COLOR)
        src = to_white_hot_bgr(img) if img is not None else img_path
        result = self.model.predict(src, conf=conf, verbose=False)[0]
        boxes = []
        for b in result.boxes:
            cls = int(b.cls[0].item())
            cx, cy, w, h = b.xywhn[0].tolist()
            boxes.append({"cls": cls, "cx": cx, "cy": cy, "w": w, "h": h,
                         "conf": float(b.conf[0].item())})
        write_yolo_txt(label_path, boxes)

    def next_image(self):
        self.load_image(self.index + 1)

    def prev_image(self):
        self.load_image(self.index - 1)

    def approve_and_next(self):
        self.save_current(mark_reviewed=True)
        self.next_image()

    def save_current(self, mark_reviewed=False):
        if self.index < 0:
            return
        lp = label_path_for(self.files[self.index], self.labels_dir)
        write_yolo_txt(lp, self.canvas.boxes)
        if mark_reviewed:
            self.review_state[os.path.basename(self.files[self.index])] = True
            self._save_state()
        self._update_progress()

    # ------------------------------------------------------------ UI helpers
    def _refresh_list(self):
        self.list_widget.blockSignals(True)
        self.list_widget.clear()
        for b in self.canvas.boxes:
            name = CLASSES[b["cls"]] if 0 <= b["cls"] < len(CLASSES) else str(b["cls"])
            text = name if b.get("conf") is None else f'{name}  ({b["conf"]:.2f})'
            self.list_widget.addItem(text)
        if 0 <= self.canvas.selected < self.list_widget.count():
            self.list_widget.setCurrentRow(self.canvas.selected)
        self.list_widget.blockSignals(False)

    def _on_box_selected(self, i):
        self.list_widget.setCurrentRow(i)

    def _on_list_row(self, row):
        if row >= 0:
            self.canvas.selected = row
            self.canvas.update()

    def _update_progress(self):
        if not self.files:
            self.progress_label.setText("No folder open")
            return
        done = sum(1 for f in self.files if self.review_state.get(os.path.basename(f)))
        self.progress_label.setText(f"{done}/{len(self.files)} reviewed")

    def closeEvent(self, ev):
        if self.index >= 0:
            self.save_current(mark_reviewed=False)
        ev.accept()


def main():
    app = QApplication(sys.argv)
    app.setWindowIcon(build_app_icon())
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
