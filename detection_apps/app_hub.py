# -*- coding: utf-8 -*-
"""
Solar Panel Anomaly Detection — single-app launcher.

One window, one menu ("Detection") that switches between the tools in this
folder instead of running each as a separate script. This is what gets
packaged into the standalone .exe (see app_hub.spec) so a user who
downloads the repo doesn't need Python installed or a command line.

Usage:
  python app_hub.py
"""
import os
import sys

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QMainWindow, QWidget, QVBoxLayout, QLabel, QPushButton

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import label_review  # noqa: E402 (needs sys.path set first)


class HubWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Solar Panel Anomaly Detection")
        self.setWindowIcon(label_review.build_app_icon())
        self.resize(560, 340)

        self._label_review_win = None

        central = QWidget()
        layout = QVBoxLayout(central)
        layout.setContentsMargins(30, 30, 30, 30)
        layout.setSpacing(16)

        title = QLabel("Solar Panel Anomaly Detection")
        title.setStyleSheet("font-size: 20px; font-weight: bold;")
        subtitle = QLabel("Pick a tool from the Detection menu, or use the button below.")
        subtitle.setStyleSheet("color: #888;")
        subtitle.setWordWrap(True)

        btn_label_review = QPushButton("Open Label Review")
        btn_label_review.setStyleSheet("padding: 10px; font-weight: bold;")
        btn_label_review.clicked.connect(self.open_label_review)

        layout.addWidget(title)
        layout.addWidget(subtitle)
        layout.addWidget(btn_label_review)
        layout.addStretch()
        self.setCentralWidget(central)

        menu = self.menuBar().addMenu("Detection")
        act_label_review = menu.addAction("Label Review...")
        act_label_review.triggered.connect(self.open_label_review)
        menu.addSeparator()
        menu.addAction("Exit", self.close)

    def open_label_review(self):
        if self._label_review_win is None:
            self._label_review_win = label_review.MainWindow()
        self._label_review_win.show()
        self._label_review_win.raise_()
        self._label_review_win.activateWindow()


def main():
    app = QApplication(sys.argv)
    app.setWindowIcon(label_review.build_app_icon())
    win = HubWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
