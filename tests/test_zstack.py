"""Unit and Qt UI integration tests for SOMA native Z-stack analysis & Sensofar height fusion."""
from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import pytest
from PySide6.QtCore import QCoreApplication
from PySide6.QtWidgets import QApplication

from overlay_measure.theme import manager as theme_manager
from overlay_measure.ui_main import MainWindow
from overlay_measure.zstack.export import export_zstack_bundle
from overlay_measure.zstack.focus_core import (
    analyze_center_drift,
    analyze_focus_layers,
    build_height_map,
)
from overlay_measure.zstack.image_io import compute_zen_mip, discover_zstack
from overlay_measure.zstack.models import Validity, ZStackParameters, ZStackRoi
from overlay_measure.zstack.rendering import (
    colormap_lut_rgb,
    render_topography_view,
    sample_topography_at_pixel,
)
from overlay_measure.zstack.robust_center import detect_robust_center


def _make_synthetic_zstack(
    folder: Path,
    *,
    width: int = 128,
    height: int = 96,
    n_layers: int = 15,
    z_start: float = 0.0,
    z_step: float = 1.0,
    slope_x: float = 0.025,
    slope_y: float = -0.015,
    step_height_um: float = 2.0,
    drift_x_per_layer: float = 0.15,
    drift_y_per_layer: float = -0.08,
) -> Path:
    """Create a realistic confocal Z-stack with tilted plane + central raised circular pad."""
    folder.mkdir(parents=True, exist_ok=True)
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float64)
    cx0, cy0 = width * 0.5, height * 0.5
    radius = min(width, height) * 0.22

    # True surface Z(x, y): tilted plane + raised circular mesa in the center
    z0_mid = z_start + 0.5 * (n_layers - 1) * z_step
    pad_mask = ((xx - cx0) ** 2 + (yy - cy0) ** 2) <= radius ** 2
    z_surface = z0_mid + slope_x * (xx - cx0) + slope_y * (yy - cy0) + np.where(pad_mask, step_height_um, 0.0)

    # Fine XY optical texture (concentric rings + crosshatch) to verify Sensofar luminance preservation
    texture = 0.72 + 0.28 * (0.5 + 0.5 * np.sin(xx * 0.45) * np.cos(yy * 0.45))
    pad_reflectance = np.where(pad_mask, 1.35, 0.78) * texture

    sigma_z = 2.1 * z_step
    for idx in range(n_layers):
        z_cur = z_start + idx * z_step
        cx = cx0 + idx * drift_x_per_layer
        cy = cy0 + idx * drift_y_per_layer
        mark = ((xx - cx) ** 2 + (yy - cy) ** 2) <= radius ** 2
        refl = np.where(mark, 1.35, 0.78) * texture
        z_eff = z0_mid + slope_x * (xx - cx0) + slope_y * (yy - cy0) + np.where(mark, step_height_um, 0.0)
        confocal = 25.0 + 165.0 * refl * np.exp(-0.5 * ((z_cur - z_eff) / sigma_z) ** 2)
        img_u8 = np.clip(np.round(confocal), 0, 255).astype(np.uint8)
        out_path = folder / f"slice_{idx + 1}.png"
        ok, buf = cv2.imencode(".png", img_u8)
        assert ok
        buf.tofile(str(out_path))
    return folder


def _pump_until(predicate, timeout_ms: int = 12000) -> None:
    import time

    deadline = time.monotonic() + timeout_ms / 1000.0
    while time.monotonic() < deadline:
        QCoreApplication.processEvents()
        if predicate():
            return
        time.sleep(0.02)
    raise AssertionError("Timed out waiting for async Z-stack worker")


def test_discover_and_zen_mip_natural_order(tmp_path: Path) -> None:
    stack_dir = _make_synthetic_zstack(tmp_path / "stack_nat", n_layers=12, width=64, height=48)
    identity = discover_zstack(stack_dir)
    assert len(identity.ordered_files) == 12
    assert identity.ordered_files[1].name == "slice_2.png"
    assert identity.ordered_files[9].name == "slice_10.png"
    assert identity.image_shape == (48, 64)

    mip = compute_zen_mip(identity.ordered_files)
    assert mip.shape == (48, 64)
    # Verify strict pixelwise maximum against first and middle slices
    first = cv2.imread(str(identity.ordered_files[0]), cv2.IMREAD_GRAYSCALE)
    mid = cv2.imread(str(identity.ordered_files[6]), cv2.IMREAD_GRAYSCALE)
    assert np.all(mip >= first)
    assert np.all(mip >= mid)


def test_focus_layers_sublayer_gaussian_and_parabola(tmp_path: Path) -> None:
    # Flat surface with true focus at z = 6.35 um
    folder = tmp_path / "focus_flat"
    folder.mkdir()
    z_true = 6.35
    for idx in range(13):
        z = float(idx)
        intensity = 20.0 + 180.0 * math.exp(-0.5 * ((z - z_true) / 2.2) ** 2)
        img = np.full((32, 32), int(round(intensity)), dtype=np.uint8)
        cv2.imwrite(str(folder / f"z_{idx:02d}.png"), img)

    identity = discover_zstack(folder)
    paths = [str(p) for p in identity.ordered_files]

    res_gauss = analyze_focus_layers(paths, ZStackParameters(z_refinement="高斯"))
    assert abs(res_gauss.focus_z_um - z_true) < 0.08
    assert res_gauss.r2 > 0.99
    assert res_gauss.best_layer_index == 6

    res_para = analyze_focus_layers(paths, ZStackParameters(z_refinement="抛物线"))
    assert abs(res_para.focus_z_um - z_true) < 0.25


def test_build_height_map_tilted_plane_and_sensofar_rendering(tmp_path: Path) -> None:
    slope_x = 0.03
    slope_y = -0.02
    stack_dir = _make_synthetic_zstack(
        tmp_path / "topo",
        width=96,
        height=72,
        n_layers=15,
        slope_x=slope_x,
        slope_y=slope_y,
        step_height_um=0.0,
        drift_x_per_layer=0.0,
        drift_y_per_layer=0.0,
    )
    identity = discover_zstack(stack_dir)
    paths = [str(p) for p in identity.ordered_files]

    params_mip = ZStackParameters(grid_px=4, projection_method="ZEN MIP", pixel_size_x_um=1.0, pixel_size_y_um=1.0)
    res_mip = build_height_map(paths, params_mip)
    assert res_mip.validity is Validity.VALID
    assert res_mip.optical_image.shape == (72, 96)
    assert res_mip.projection is not None and res_mip.projection.kind == "mip"

    # V2.6.6 physical Y-up convention: slope_y is defined per +y_px (downward),
    # so dz/dy_up = -slope_y.
    expected_rx_deg = math.degrees(math.atan(-slope_y))
    expected_ry_deg = math.degrees(-math.atan(slope_x))
    assert abs(res_mip.statistics["rx_deg"] - expected_rx_deg) < 0.25
    assert abs(res_mip.statistics["ry_deg"] - expected_ry_deg) < 0.25
    assert res_mip.statistics["rms_residual_um"] < 0.25

    # Gaussian EDF should produce a distinct projection kind
    params_edf = ZStackParameters(grid_px=4, projection_method="Gaussian EDF")
    res_edf = build_height_map(paths, params_edf)
    assert res_edf.projection is not None and res_edf.projection.kind == "gaussian_edf"
    assert res_edf.optical_image.shape == (72, 96)

    # All 5 rendering modes + hover sampling + colormap LUT
    for mode in ("sensofar_fusion", "residual_fusion", "optical", "height", "residual"):
        rendered = render_topography_view(res_mip, view_mode=mode, opacity=0.6, colormap_key="turbo")
        assert rendered.rgb.shape == (72, 96, 3)
        assert rendered.rgb.dtype == np.uint8
        assert rendered.has_colorbar is (mode != "optical")

    dn, z_um, dz_um = sample_topography_at_pixel(res_mip, 48.0, 36.0)
    assert np.isfinite(dn) and np.isfinite(z_um) and np.isfinite(dz_um)
    lut = colormap_lut_rgb("turbo")
    assert lut.shape == (256, 3)

    # Bundle export
    out_dir = tmp_path / "exported"
    rendered = render_topography_view(res_mip, view_mode="sensofar_fusion")
    written = export_zstack_bundle(out_dir, height_result=res_mip, rendered=rendered)
    names = {p.name for p in written}
    assert "zstack_mip.tif" in names
    assert "zstack_sensofar_overlay.png" in names
    assert "zstack_height_map_um.csv" in names
    assert "zstack_topography_stats.csv" in names


def test_robust_center_and_drift(tmp_path: Path) -> None:
    from overlay_measure.models import DetectionParams
    from overlay_measure.zstack.focus_core import detect_soma_center

    stack_dir = _make_synthetic_zstack(
        tmp_path / "drift",
        width=120,
        height=120,
        n_layers=9,
        slope_x=0.0,
        slope_y=0.0,
        step_height_um=0.0,
        drift_x_per_layer=0.4,
        drift_y_per_layer=-0.2,
    )
    identity = discover_zstack(stack_dir)
    roi = ZStackRoi(20, 20, 80, 80)
    mid_img = cv2.imread(str(identity.ordered_files[4]), cv2.IMREAD_GRAYSCALE)

    # Verify SOMA native engine across Robust Center, Circle, and Region Center
    for roi_type, expected_mode in (
        ("Robust Center", "EdgeCenter"),
        ("Circle", "Circle"),
        ("Region Center", "RegionCenter"),
    ):
        center = detect_soma_center(mid_img, roi, soma_params=DetectionParams(), roi_type=roi_type)
        assert center.validity is Validity.VALID
        assert abs(center.center_x_px - (60.0 + 4 * 0.4)) < 1.2
        assert abs(center.center_y_px - (60.0 + 4 * -0.2)) < 1.2
        assert center.diagnostics.get("fitting_mode") == expected_mode

    # Verify SOMA-powered layer-by-layer drift
    rows = analyze_center_drift(
        [str(p) for p in identity.ordered_files],
        ZStackParameters(roi=roi),
        soma_params=DetectionParams(),
        roi_type="Circle",
    )
    valid = [r for r in rows if r["valid"]]
    assert len(valid) >= 7
    assert valid[0]["fitting_mode"] == "Circle"
    assert valid[-1]["dx_um"] > 1.5
    # drift_y_per_layer = -0.2 moves upward (dy_px < 0), so Y-up dy_um > 0.
    assert valid[-1]["dy_px"] < -0.5
    assert valid[-1]["dy_um"] > 0.5


def test_zstack_workbench_end_to_end_and_soma_handoff(tmp_path: Path) -> None:
    app = QApplication.instance() or QApplication([])
    stack_dir = _make_synthetic_zstack(tmp_path / "ui_stack", width=96, height=72, n_layers=9)

    win = MainWindow()
    try:
        assert hasattr(win, "zstack_action")
        win.start_zstack_workbench()
        dlg = win._zstack_dialog
        assert dlg is not None

        dlg.load_folder(stack_dir)
        _pump_until(lambda: dlg._dataset is not None and not dlg.is_worker_running())
        assert dlg._mip_image is not None

        # Run FOV Sensofar topography
        dlg.mode_tabs.setCurrentIndex(0)
        dlg.run_active_analysis()
        _pump_until(lambda: dlg._height_result is not None and not dlg.is_worker_running())
        assert dlg._rendered_topography is not None
        assert dlg._rendered_topography.has_colorbar is True

        # Switch opacity and view mode
        dlg.opacity_slider.setValue(75)
        dlg.view_mode_combo.setCurrentIndex(1)  # residual_fusion
        assert dlg._rendered_topography is not None

        # Run Focus Z curve
        dlg.mode_tabs.setCurrentIndex(1)
        dlg.run_active_analysis()
        _pump_until(lambda: dlg._focus_result is not None and not dlg.is_worker_running())
        assert dlg.curve_widget.isVisible()

        # Send MIP to SOMA MainWindow upper and lower layers
        dlg.mip_toggle_btn.setChecked(True)
        dlg._on_mip_toggled(True)
        dlg.send_current_image_to_main("upper")
        assert win.upper_canvas.image is not None

        dlg.send_current_image_to_main("lower")
        assert win._current_mode() == "Dual Image"
        assert win.lower_canvas.image is not None

        # Theme toggle sanity check
        theme_manager().set_preference("dark")
        QCoreApplication.processEvents()
        theme_manager().set_preference("light")
        QCoreApplication.processEvents()

        dlg.close()
    finally:
        win.close()
        app.processEvents()


def test_topography_rejects_collinear_points_and_rx_is_negative_for_downward_rising_plane(tmp_path: Path) -> None:
    # Plane rising as image row increases (slope_y > 0) must yield Rx < 0 under Y-up coordinates.
    stack_dir = _make_synthetic_zstack(
        tmp_path / "collinear",
        width=64,
        height=64,
        n_layers=11,
        slope_x=0.0,
        slope_y=0.03,
        step_height_um=0.0,
        drift_x_per_layer=0.0,
        drift_y_per_layer=0.0,
    )
    paths = [str(p) for p in discover_zstack(stack_dir).ordered_files]

    full_res = build_height_map(paths, ZStackParameters(grid_px=8, pixel_size_x_um=1.0, pixel_size_y_um=1.0))
    assert full_res.statistics["rx_deg"] < -1.0

    # Exclude every row except the single top grid row [0, 8): remaining points are strictly collinear.
    params_single_row = ZStackParameters(
        grid_px=8,
        pixel_size_x_um=1.0,
        pixel_size_y_um=1.0,
        exclude_rois=[ZStackRoi(0, 8, 64, 56)],
    )
    with pytest.raises(ValueError, match="共线"):
        build_height_map(paths, params_single_row)


def test_center_drift_downward_row_motion_gives_negative_dy_um(tmp_path: Path) -> None:
    from overlay_measure.models import DetectionParams

    stack_dir = _make_synthetic_zstack(
        tmp_path / "drift_down",
        width=120,
        height=120,
        n_layers=9,
        slope_x=0.0,
        slope_y=0.0,
        step_height_um=0.0,
        drift_x_per_layer=0.0,
        drift_y_per_layer=0.3,
    )
    paths = [str(p) for p in discover_zstack(stack_dir).ordered_files]
    rows = analyze_center_drift(
        paths,
        ZStackParameters(roi=ZStackRoi(20, 20, 80, 80), pixel_size_x_um=1.0, pixel_size_y_um=1.0),
        soma_params=DetectionParams(),
        roi_type="Circle",
    )
    valid = [r for r in rows if r["valid"]]
    assert len(valid) >= 7
    assert valid[-1]["dy_px"] > 1.0
    assert valid[-1]["dy_um"] < -1.0


def test_zstack_workbench_hover_uses_y_up_physical_coordinate() -> None:
    app = QApplication.instance() or QApplication([])
    win = MainWindow()
    try:
        win.start_zstack_workbench()
        dlg = win._zstack_dialog
        assert dlg is not None
        dlg._height_result = None
        dlg._showing_mip = False
        dlg._current_layer_image = np.full((20, 30), 100, dtype=np.uint8)
        dlg.px_x_spin.setValue(0.5)
        dlg.px_y_spin.setValue(0.5)
        dlg._on_canvas_hovered(6.0, 4.0)
        # H=20, y_px=4, pixel_size_y=0.5 => (20 - 4) * 0.5 = 8.00 um
        assert "X: 3.00 μm" in dlg.hover_label.text()
        assert "Y: 8.00 μm" in dlg.hover_label.text()
        dlg.close()
    finally:
        win.close()
        app.processEvents()


def test_zstack_workbench_supports_left_right_up_down_arrow_keys(tmp_path: Path) -> None:
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QKeyEvent

    for idx in range(4):
        cv2.imwrite(str(tmp_path / f"z_{idx + 1:02d}.png"), np.full((32, 32), 40 + idx * 30, dtype=np.uint8))

    app = QApplication.instance() or QApplication([])
    win = MainWindow()
    try:
        win.start_zstack_workbench()
        dlg = win._zstack_dialog
        assert dlg is not None
        dlg.load_folder(tmp_path)
        if dlg._worker is not None:
            dlg._worker.wait(5000)
        app.processEvents()
        assert dlg.layer_spin.isEnabled()
        assert dlg.layer_spin.value() == 1

        dlg.keyPressEvent(QKeyEvent(QKeyEvent.KeyPress, Qt.Key_Right, Qt.NoModifier))
        assert dlg.layer_spin.value() == 2
        dlg.keyPressEvent(QKeyEvent(QKeyEvent.KeyPress, Qt.Key_Down, Qt.NoModifier))
        assert dlg.layer_spin.value() == 3
        dlg.keyPressEvent(QKeyEvent(QKeyEvent.KeyPress, Qt.Key_Up, Qt.NoModifier))
        assert dlg.layer_spin.value() == 2
        dlg.keyPressEvent(QKeyEvent(QKeyEvent.KeyPress, Qt.Key_Left, Qt.NoModifier))
        assert dlg.layer_spin.value() == 1
        dlg.close()
    finally:
        win.close()
        app.processEvents()


def test_receive_zstack_image_preserves_existing_main_batch_preview(tmp_path: Path) -> None:
    from overlay_measure.batch_image_store import BatchImageRef
    from overlay_measure.models import ImageData

    paths = []
    for idx in range(3):
        p = tmp_path / f"z_{idx + 1:02d}.png"
        cv2.imwrite(str(p), np.full((32, 32), 50 + idx * 20, dtype=np.uint8))
        paths.append(p)

    app = QApplication.instance() or QApplication([])
    win = MainWindow()
    try:
        win._set_combo_value(win.measurement_run_mode_combo, "Batch")
        win.batch_images["Mark1"]["upper"] = [BatchImageRef.from_path(str(p)) for p in paths]
        win._batch_detail_last_single_index = 1
        win._sync_current_mark_images()
        win._refresh_all_widgets()
        assert not win.batch_preview_nav.isHidden()

        mip_img = ImageData(
            path="zstack://mip",
            gray=np.full((32, 32), 200.0, dtype=np.float32),
            display_name="Z-stack MIP",
            source_dtype="uint8",
            source_min=0.0,
            source_max=255.0,
        )
        win._receive_zstack_image("upper", mip_img)
        app.processEvents()

        # Batch preview stays active, original 3 frames preserved, MIP appended as 4/4 and displayed
        assert win._is_batch_mode() is True
        assert not win.batch_preview_nav.isHidden()
        assert len(win.batch_images["Mark1"]["upper"]) == 4
        assert win._batch_detail_last_single_index == 4
        assert win.upper_image is not None
        assert win.upper_image.display_name == "Z-stack MIP"
        assert "4/4" in win.batch_preview_index_label.text()

        # Stepping left returns to the original 3rd batch slice cleanly
        win.show_previous_batch_preview()
        assert win._batch_detail_last_single_index == 3
        assert Path(win.upper_image.path) == paths[2]
    finally:
        win.close()
        app.processEvents()
