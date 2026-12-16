from __future__ import annotations

import sys

from PyQt6.QtWidgets import QApplication

from marmoset_tracker.ui.main_window import MainWindow
from marmoset_tracker.ui.tracking_style import UI_FONT_FAMILY


def main() -> int:
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    font = app.font()
    font.setFamily(UI_FONT_FAMILY)
    app.setFont(font)
    app.setStyleSheet("""
        QWidget { font-family: "%s"; }
        QMainWindow, QWidget { background-color: #f5f7fa; color: #213047; }
        QGroupBox { border: 1px solid #d3dce8; border-radius: 8px;
                    margin-top: 14px; padding: 14px 10px 10px; font-weight: 600; }
        QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 5px; }
        QPushButton { background: #ffffff; border: 1px solid #bdcbdc; border-radius: 5px;
                      padding: 6px 12px; }
        QPushButton:hover { background: #e7f0fb; border-color: #6b93c3; }
        QPushButton:pressed { background: #d7e7f8; }
        QPushButton:disabled { color: #98a5b5; background: #edf0f4; }
        QTabWidget::pane { border: 1px solid #d3dce8; background: #ffffff; }
        QTabBar::tab { background: #e8edf4; padding: 8px 16px; border: 1px solid #d3dce8; }
        QTabBar::tab:selected { background: #ffffff; color: #225d9d; }
        QTableWidget, QComboBox, QSpinBox { background: #ffffff; }
    """ % UI_FONT_FAMILY)
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
