import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
from overlay_measure.ui_main import MainWindow


@pytest.mark.parametrize('size',[(1120,720),(1366,768),(1500,920)])
def test_engineering_diagnostics_entry_is_visible_and_opens_dialog(size):
    app=QApplication.instance() or QApplication([])
    window=MainWindow()
    try:
        window._set_operation_mode('Engineering',authenticated=True)
        window.resize(*size);window.show();app.processEvents()
        more_btn=window.more_actions_btn
        action=window.soma_diagnostics_action
        assert window.command_bar.layout().indexOf(more_btn)>=0
        assert more_btn.isVisible()
        assert window.command_bar.rect().contains(more_btn.geometry())
        assert not window.soma_diagnostics_btn.isVisible()
        assert action.isVisible()
        assert action.isEnabled()
        action.trigger()
        app.processEvents()
        assert window._soma_diagnostics_dialog.isVisible()
        assert window._soma_diagnostics_dialog.session.a is None
        window._soma_diagnostics_dialog.close()
        window._set_calculation_running(True)
        assert not action.isEnabled()
        window._set_calculation_running(False)
        assert action.isVisible()
        assert action.isEnabled()
    finally:
        window.close();app.processEvents()


@pytest.mark.parametrize('width', [1120, 1500])
@pytest.mark.parametrize('with_batch_nav', [False, True])
def test_toolbar_density_keeps_three_actions_complementary(width, with_batch_nav):
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    try:
        window._set_operation_mode('Engineering', authenticated=True)
        if with_batch_nav:
            window.batch_preview_nav.setVisible(True)
        window.resize(width, 720)
        window.show()
        window._update_toolbar_density()
        app.processEvents()

        pairs = (
            (window.display_enhance_check, window.display_enhance_action),
            (window.reset_view_btn, window.fit_view_action),
            (window.reset_measurement_btn, window.reset_measurement_action),
        )
        for toolbar_widget, menu_action in pairs:
            assert toolbar_widget.isVisible() != menu_action.isVisible()
    finally:
        window.close()
        app.processEvents()
