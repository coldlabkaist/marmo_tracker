from PyQt6.QtWidgets import QDoubleSpinBox


class MovementRadiusControl(QDoubleSpinBox):
    def __init__(self):
        super().__init__()
        self.setAccessibleName("Movement jitter radius")
        self.setDecimals(1)
        self.setRange(0, 100)
        self.setSingleStep(0.5)
        self.setSuffix(" mm")
        self.setSpecialValueText("Off")
        self.setKeyboardTracking(False)
        self.setToolTip("Movement within this radius of the last filtered position counts as zero. "
                        "Beyond the radius, only the excess counts. Off shows raw movement.")
