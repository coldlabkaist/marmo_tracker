"""Application typography and Qt styles for the tracking workspaces."""

UI_FONT_FAMILY = "Segoe UI"
FRAME_FONT_STYLE = "font-family: Consolas, monospace;"
TRACKING_COLORS = {
    "surface": "#eef1f3", "control": "#ffffff", "edge": "#bdc7cd", "hover": "#e0e7eb",
    "ink": "#20323b", "muted": "#667780", "accent": "#235d70",
    "monitor": "#263238", "monitor_text": "#e0eaec", "monitor_secondary": "#bccacc",
    "cage_floor": "#83939c", "cage_axis": "#566872",
}

TRACKING_STYLE = """
    QWidget {
        background-color: %(surface)s; color: %(ink)s; font-family: "%(ui_font)s";
    }
    QPushButton {
        background: %(control)s; border: 1px solid %(edge)s; border-radius: 2px;
        padding: 3px 10px; min-height: 18px;
    }
    QPushButton:hover { background: %(hover)s; }
    QPushButton:pressed { background: %(edge)s; }
    QPushButton:focus, QComboBox:focus,
    QSpinBox:focus, QTableWidget:focus {
        border: 1px solid %(accent)s;
    }
    QPushButton:disabled { color: %(muted)s; background: %(surface)s; }
    QPushButton#modeChoice {
        text-align: left; font-weight: 600; padding: 5px 12px; min-height: 24px;
        border: 0; border-bottom: 1px solid %(edge)s; border-radius: 0;
    }
    QPushButton#modeChoice:hover { background: %(hover)s; }
    QPushButton#modeChoice:focus {
        background: %(hover)s; border-left: 3px solid %(accent)s; padding-left: 9px;
    }
    QPushButton#modeChoice:pressed { background: %(edge)s; }
    QLabel#modeInput { background: transparent; color: %(muted)s; font-weight: normal; }
    QPushButton#trackingPlay {
        background: %(accent)s; color: white; border-color: %(accent)s; min-width: 42px;
    }
    QPushButton#trackingPlay:focus { border: 2px solid %(ink)s; padding: 2px 9px; }
    QPushButton#trackingPlay:hover { background: %(ink)s; }
    QPushButton#trackingPlay:disabled { background: %(surface)s; color: %(muted)s; border-color: %(edge)s; }
    QComboBox, QSpinBox { background: %(control)s; }
    QComboBox:disabled, QSpinBox:disabled { color: %(muted)s; background: %(surface)s; }
    QGroupBox#trackingMonitor {
        background: %(monitor)s; border: 0; border-radius: 0; margin: 0; padding: 0;
    }
    QLabel#monitorTitle, QLabel#monitorFrame {
        background: %(monitor)s; color: %(monitor_text)s;
    }
    QLabel#monitorSource { background: %(monitor)s; color: %(monitor_secondary)s; }
    QLabel#monitorTitle, QLabel#detectionTitle, QLabel#analysisHeading { font-weight: 600; }
    QLabel#monitorFrame { %(frame_font_style)s }
    QTableWidget {
        background: %(control)s; alternate-background-color: %(surface)s;
        selection-background-color: %(accent)s; selection-color: white; border: 1px solid %(edge)s;
    }
    QHeaderView::section {
        background: %(hover)s; color: %(ink)s; font-weight: 600; padding: 3px 5px;
        border: 0; border-bottom: 1px solid %(edge)s;
    }
    QTableWidget::item { padding: 0 5px; }
    QLabel#trackingQuality, QLabel#analysisNote { color: %(muted)s; }
    QTabWidget#analysisViews::pane { border: 1px solid %(edge)s; }
    QTabWidget#analysisViews > QTabBar::tab {
        background: %(surface)s; color: %(ink)s; border: 0; padding: 5px 12px;
        border-bottom: 2px solid transparent;
    }
    QTabWidget#analysisViews > QTabBar::tab:selected {
        background: %(control)s; border-bottom-color: %(accent)s; font-weight: 600;
    }
    QMenu::item:selected { background: %(accent)s; color: white; }
    PairComparisonMenu::item:disabled { color: %(muted)s; }
""" % {**TRACKING_COLORS, "ui_font": UI_FONT_FAMILY, "frame_font_style": FRAME_FONT_STYLE}
