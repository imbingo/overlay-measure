from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QPointF, QSettings, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication

from overlay_measure.image_diagnostics import (
    compute_line_profile,
    compute_roi_histogram,
    extract_roi_pixels,
    histogram_summary_text,
    histogram_to_csv,
    inspect_pixel,
    profile_summary_text,
    profile_to_csv,
    render_preview_rgb,
    roi_pixel_mask,
)
from overlay_measure.models import ImageData, Roi
from overlay_measure.theme import manager as theme_manager
from overlay_measure.ui_image_diagnostics import ImageDiagnosticsDialog
from overlay_measure.ui_main import MainWindow


def _synthetic_mark_image(dtype: str = "uint8", *, overexpose: bool = False) -> ImageData:
    h, w = 128, 128
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.hypot(xx - 64.0, yy - 64.0)
    # Distinct gray bands: inner circle = 40, annulus (24..42) = 180, outer background = 110
    gray = np.full((h, w), 110.0, dtype=np.float32)
    gray[(r >= 24.0) & (r <= 42.0)] = 180.0
    gray[r < 24.0] = 40.0
    if overexpose:
        gray[0:20, 0:20] = 255.0
        gray[108:128, 108:128] = 0.0
    if dtype == "uint16":
        gray = gray * 10.0 + 1000.0
    return ImageData(
        path="synthetic.tif",
        gray=gray,
        display_name="synthetic.tif",
        source_dtype=dtype,
        source_min=float(np.min(gray)),
        source_max=float(np.max(gray)),
    )


def test_true_geometry_roi_mask_separates_annulus_circle_and_rotated_ellipse():
    img = _synthetic_mark_image("uint8")
    # Annulus covering [26..40] around (64, 64) should see ONLY the 180 ring, not inner 40 or outer 110
    annulus = Roi(24.0, 24.0, 80.0, 80.0, roi_type="Annulus", inner_ratio=0.65)
    annulus_pixels = extract_roi_pixels(img, annulus)
    assert annulus_pixels.size > 500
    assert np.allclose(annulus_pixels, 180.0)

    # Inner circle (r <= 20) should see ONLY 40
    circle = Roi(44.0, 44.0, 40.0, 40.0, roi_type="Circle")
    circle_pixels = extract_roi_pixels(img, circle)
    assert circle_pixels.size > 500
    assert np.allclose(circle_pixels, 40.0)

    # Rotated ellipse inside the inner circle should strictly stay inside radius 20
    ellipse = Roi(48.0, 54.0, 32.0, 20.0, roi_type="Ellipse", angle_deg=35.0)
    ellipse_pixels = extract_roi_pixels(img, ellipse)
    assert ellipse_pixels.size > 200
    assert np.allclose(ellipse_pixels, 40.0)

    # Rotated rectangular ring excludes its own inner hole
    rect_ring = Roi(34.0, 34.0, 60.0, 60.0, roi_type="Rectangular Ring", inner_ratio=0.6, angle_deg=20.0)
    _, ring_mask = roi_pixel_mask(img.gray.shape, rect_ring)
    _, full_rect_mask = roi_pixel_mask(img.gray.shape, Roi(34.0, 34.0, 60.0, 60.0, roi_type="Rectangle"))
    assert int(np.count_nonzero(ring_mask)) < int(np.count_nonzero(full_rect_mask))


def test_histogram_stats_saturation_and_export_formats():
    img = _synthetic_mark_image("uint8", overexpose=True)
    hist = compute_roi_histogram(img, None, bins=64, full_range=True)
    assert hist.count == 128 * 128
    assert hist.has_saturation_limits is True
    assert hist.over_count == 400
    assert hist.under_count == 400
    assert pytest.approx(hist.over_pct, abs=1e-4) == 100.0 * 400 / (128 * 128)
    assert pytest.approx(hist.under_pct, abs=1e-4) == 100.0 * 400 / (128 * 128)
    assert hist.range_min == 0.0
    assert hist.range_max == 255.0
    assert int(np.sum(hist.counts)) == hist.count
    assert pytest.approx(float(hist.cdf[-1]), abs=1e-6) == 1.0

    csv_text = histogram_to_csv(hist)
    assert csv_text.startswith("bin_index,gray_low,gray_high,count,ratio,cdf\n")
    assert len(csv_text.strip().splitlines()) == 65
    summary = histogram_summary_text(hist)
    assert "Count=16384" in summary
    assert "OverPct=" in summary

    # Float32 images should not report false integer saturation limits
    float_img = ImageData("f.npy", np.full((16, 16), 42.5, dtype=np.float32), "f.npy", "float32", 42.5, 42.5)
    fhist = compute_roi_histogram(float_img, None, bins=32, full_range=False)
    assert fhist.has_saturation_limits is False
    assert fhist.over_count == 0
    assert fhist.count == 256
    assert fhist.pv == 0.0
    assert fhist.range_max > fhist.range_min


def test_line_profile_width_averaging_reduces_noise_and_finds_edge_gradient():
    # Sharp vertical step edge at x=50 with alternating +/-10 row noise
    gray = np.zeros((64, 100), dtype=np.float32)
    gray[:, 50:] = 200.0
    row_noise = np.where((np.arange(64) % 2) == 0, 10.0, -10.0).astype(np.float32)[:, None]
    gray += row_noise
    img = ImageData("step.tif", gray, "step.tif", "uint8", 0.0, 255.0)

    p1 = compute_line_profile(img, (10.0, 32.0), (90.0, 32.0), pixel_size_x_um=0.5, pixel_size_y_um=0.5, line_width_px=1)
    p5 = compute_line_profile(img, (10.0, 32.0), (90.0, 32.0), pixel_size_x_um=0.5, pixel_size_y_um=0.5, line_width_px=5)
    assert p1 is not None and p5 is not None
    assert pytest.approx(p1.length_um, abs=1e-6) == 40.0
    # Left plateau is at x=10..40 (indices 0..30): width-5 average cancels alternating +/-10 noise significantly
    assert abs(float(np.mean(p5.values[:25]))) < abs(float(np.mean(p1.values[:25])))
    # Edge at x=50 is 40 px = 20.0 um from x=10
    assert abs(p5.peak_distance_um - 20.0) <= 0.75
    assert p5.max_gradient > 100.0

    csv_text = profile_to_csv(p5)
    assert csv_text.startswith("distance_um,gray_dn,abs_gradient_dn_per_um\n")
    assert "LineWidthPx=5" in profile_summary_text(p5)


def test_pixel_inspection_uses_v266_y_up_coordinates_and_preview_is_non_destructive():
    img = _synthetic_mark_image("uint8", overexpose=True)
    raw_before = img.gray.copy()

    info = inspect_pixel(img, 10.0, 20.0, pixel_size_x_um=0.25, pixel_size_y_um=0.5)
    assert info is not None
    assert info.x_px == 10 and info.y_px == 20
    assert pytest.approx(info.x_um, abs=1e-6) == 2.5
    assert pytest.approx(info.y_um, abs=1e-6) == (128.0 - 20.0) * 0.5

    bounds, mask = roi_pixel_mask(img.gray.shape, Roi(44.0, 44.0, 40.0, 40.0, roi_type="Circle"))
    for lut in ("gray", "turbo", "hot"):
        rgb = render_preview_rgb(
            img,
            bc_min=20.0,
            bc_max=200.0,
            lut=lut,
            highlight_saturation=True,
            mask_bounds=bounds,
            mask_2d=mask,
        )
        assert rgb.shape == (128, 128, 3)
        assert rgb.dtype == np.uint8
        # Top-left saturated pixel (255) highlighted red
        assert tuple(int(c) for c in rgb[0, 0]) == (244, 63, 94)
        # Bottom-right underexposed pixel (0) highlighted blue
        assert tuple(int(c) for c in rgb[127, 127]) == (59, 130, 246)

    # Raw image pixels must remain completely untouched
    assert np.array_equal(img.gray, raw_before)


def test_dialog_end_to_end_with_mainwindow_roi_bc_custom_roi_and_themes(tmp_path):
    app = QApplication.instance() or QApplication([])
    controller = theme_manager()
    prev_settings, prev_pref = controller.settings, controller.preference
    controller.settings = QSettings(str(tmp_path / "theme.ini"), QSettings.IniFormat)
    controller.set_preference("light", persist=False)

    window = MainWindow()
    try:
        img = _synthetic_mark_image("uint8", overexpose=True)
        window._set_image_for_layer("Mark1", "upper", img, "single")
        window._sync_current_mark_images()
        annulus = Roi(24.0, 24.0, 80.0, 80.0, roi_type="Annulus", inner_ratio=0.65)
        window.marks["Mark1"].add_roi("upper", annulus)
        initial_roi_count = len(window.marks["Mark1"].roi_entries("upper"))

        window.start_image_diagnostics()
        dialog = window._image_diagnostics_dialog
        assert isinstance(dialog, ImageDiagnosticsDialog)
        assert dialog.isVisible()
        assert dialog._last_hist is not None
        assert dialog._last_hist.count > 0
        # Default selects the annulus ROI (pure 180 ring -> healthy verdict)
        assert pytest.approx(dialog._last_hist.mean, abs=1e-4) == 180.0
        assert "曝光正常" in dialog.verdict_label.text()

        # Switch to Full Image -> overexposed verdict appears
        full_idx = dialog.roi_combo.findData("full")
        assert full_idx >= 0
        dialog.roi_combo.setCurrentIndex(full_idx)
        app.processEvents()
        assert dialog._last_hist.count == 128 * 128
        assert "存在过曝" in dialog.verdict_label.text()

        # Advanced options start collapsed; opening them exposes Log / B&C / LUT / bin table
        assert dialog.advanced_box.isHidden()
        dialog.advanced_toggle_btn.setChecked(True)
        app.processEvents()
        assert dialog.advanced_box.isVisible()

        raw_mean_before = dialog._last_hist.mean
        dialog._auto_stretch_bc()
        dialog.lut_combo.setCurrentIndex(1)  # Turbo
        dialog.log_scale_btn.setChecked(True)
        app.processEvents()
        assert dialog._last_hist.mean == raw_mean_before

        dialog.list_toggle_btn.setChecked(True)
        app.processEvents()
        assert dialog.hist_table.isVisible()
        assert dialog.hist_table.rowCount() > 0

        # Draw a temporary custom ROI: updates histogram, does NOT pollute MainWindow recipe
        dialog.set_tool("rect")
        dialog._on_custom_roi_changed(Roi(48.0, 48.0, 28.0, 28.0, roi_type="Rectangle"))
        app.processEvents()
        assert dialog._active_roi_key == "custom"
        assert pytest.approx(dialog._last_hist.mean, abs=1e-4) == 40.0
        assert len(window.marks["Mark1"].roi_entries("upper")) == initial_roi_count

        # Switch to Line Profile tab and test line width + gradient
        dialog.set_tool("line")
        dialog.line_width_slider.setValue(7)
        dialog._on_profile_line_changed((10.0, 64.0), (118.0, 64.0))
        app.processEvents()
        assert dialog._active_tab == 1
        assert dialog._last_profile is not None
        assert dialog._last_profile.line_width_px == 7
        assert dialog._last_profile.pv >= 130.0

        # Theme round-trip (light -> dark -> light) without errors
        controller.set_preference("dark", persist=False)
        app.processEvents()
        dialog.repaint()
        controller.set_preference("light", persist=False)
        app.processEvents()
        dialog.repaint()

        dialog.close()
    finally:
        window.close()
        controller.set_preference(prev_pref, persist=False)
        controller.settings = prev_settings


def _make_synthetic_exposure_sequence(tmp_path: Path):
    import cv2
    from overlay_measure.exposure_sweep import load_exposure_frames_from_paths
    from overlay_measure.models import DetectionParams, MeasurementConfig

    h = w = 256
    cx, cy, radius = 128.0, 128.0, 52.0
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    dx, dy = xx - cx, yy - cy
    r = np.hypot(dx, dy)
    illum = np.clip(1.0 + 0.14 * (dx / 128.0) - 0.08 * (dy / 128.0), 0.72, 1.28)
    rim = 0.34 * np.exp(-((r - (radius + 4.0)) ** 2) / (2.0 * 4.2 ** 2))
    hole = 1.0 / (1.0 + np.exp(np.clip((r - radius) / 1.35, -40.0, 40.0)))
    reflectance = np.clip(0.52 + rim - 0.38 * hole, 0.06, 1.0)
    irradiance = reflectance * illum

    rng = np.random.default_rng(42)
    paths = []
    # Deliberately use plain sequential filenames (no exposure ms) in shuffled order
    levels = [20.0, 5.0, 42.0, 12.0, 55.0, 3.0, 16.0, 32.0, 8.0, 25.0, 1.5]
    for idx, exp_ms in enumerate(levels, 1):
        signal = 6.0 + 235.0 * (exp_ms / 20.0) * irradiance
        noisy = signal + rng.normal(0.0, 2.5, size=(h, w))
        img_u8 = np.clip(np.rint(noisy), 0, 255).astype(np.uint8)
        p = tmp_path / f"img_{idx:02d}.png"
        ok, buf = cv2.imencode(".png", img_u8)
        assert ok
        buf.tofile(str(p))
        paths.append(p)

    frames = load_exposure_frames_from_paths(paths)
    roi = Roi(cx - 72.0, cy - 72.0, 144.0, 144.0, roi_type="Caliper Circle", inner_ratio=0.47, caliper_count=72)
    config = MeasurementConfig(mode="Single Image", pixel_size_x_um=0.1, pixel_size_y_um=0.1)
    params = DetectionParams(gaussian_sigma_px=1.0, min_gradient=3.0, use_ransac=True, residual_limit_px=2.0, min_edge_points=20)
    return frames, roi, config, params


def test_exposure_sweep_identifies_plateau_and_rejects_overexposure(tmp_path):
    from overlay_measure.exposure_sweep import (
        evaluate_exposure_sweep,
        sweep_summary_text,
        sweep_to_csv,
    )

    frames, roi, config, params = _make_synthetic_exposure_sequence(tmp_path)
    summary = evaluate_exposure_sweep(frames, roi, params, config)
    assert summary.recommended_index is not None
    # Verify monotonic brightness sorting even though input filenames had no ms and were shuffled
    p99s = [pt.roi_p99 for pt in summary.points]
    assert p99s == sorted(p99s)

    best = summary.points[summary.recommended_index]
    assert best.valid is True
    assert best.over_pct == 0.0
    assert 120.0 <= best.roi_p99 <= 225.0
    assert len(summary.plateau_indices) >= 2
    assert any(pt.over_pct > 5.0 and pt.status == "过曝" for pt in summary.points)
    assert summary.points[-1].over_pct > 20.0
    assert summary.points[-1].pos_shift_um > 0.01

    csv_text = sweep_to_csv(summary)
    assert csv_text.startswith("index,label,exposure_ms,")
    assert len(csv_text.strip().splitlines()) == len(frames) + 1
    assert "★ 推荐" in sweep_summary_text(summary)


def test_dialog_exposure_sweep_tab_import_and_frame_scrubbing(tmp_path):
    app = QApplication.instance() or QApplication([])
    frames, roi, config, params = _make_synthetic_exposure_sequence(tmp_path)
    window = MainWindow()
    try:
        window.start_image_diagnostics()
        dialog = window._image_diagnostics_dialog
        assert dialog is not None and dialog.isVisible()
        assert dialog._active_tab == 2
        assert dialog.sweep_table.columnCount() == 5

        dialog.load_exposure_frames(frames, roi=roi, params=params, config=config)
        app.processEvents()
        assert dialog._sweep_summary is not None
        assert dialog.sweep_table.rowCount() == 11
        assert dialog._sweep_selected_idx == dialog._sweep_summary.recommended_index
        assert dialog._last_hist is not None and dialog._last_hist.over_pct == 0.0

        dialog._select_sweep_frame(10)
        app.processEvents()
        assert dialog._sweep_selected_idx == 10
        assert dialog._last_hist is not None and dialog._last_hist.over_pct > 20.0

        for idx in range(dialog.sweep_metric_combo.count()):
            dialog.sweep_metric_combo.setCurrentIndex(idx)
            app.processEvents()
            dialog.sweep_chart.repaint()

        dialog.close()
    finally:
        window.close()


def test_exposure_sweep_duplicate_filenames_preserve_distinct_frames(tmp_path):
    from overlay_measure.exposure_sweep import load_exposure_frames_from_paths
    from PIL import Image

    dir_a = tmp_path / "run-a"
    dir_b = tmp_path / "run-b"
    dir_a.mkdir()
    dir_b.mkdir()
    path_a = dir_a / "frame.tif"
    path_b = dir_b / "frame.tif"
    # Intentionally pass brighter frame first so sorting must reorder them.
    Image.fromarray(np.full((64, 64), 210, dtype=np.uint8)).save(path_a)
    Image.fromarray(np.full((64, 64), 60, dtype=np.uint8)).save(path_b)

    frames = load_exposure_frames_from_paths([str(path_a), str(path_b)])
    assert [f.label for f in frames] == ["frame.tif", "frame.tif"]

    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    try:
        window.start_image_diagnostics()
        dialog = window._image_diagnostics_dialog
        assert dialog is not None
        dialog.load_exposure_frames(frames)
        app.processEvents()
        assert len(dialog._sweep_frames) == 2
        assert dialog._sweep_frames[0].source_path != dialog._sweep_frames[1].source_path
        assert Path(dialog._sweep_frames[0].source_path) == path_b
        assert Path(dialog._sweep_frames[1].source_path) == path_a

        # Re-evaluating must still produce two distinct P99 values (not merged into one frame).
        dialog._run_exposure_sweep()
        app.processEvents()
        p99s = [pt.roi_p99 for pt in dialog._sweep_summary.points]
        assert len(p99s) == 2
        assert p99s[0] == pytest.approx(60.0, abs=1.0)
        assert p99s[1] == pytest.approx(210.0, abs=1.0)
        dialog.close()
    finally:
        window.close()
        app.processEvents()


def test_line_profile_ignores_nan_for_statistics_and_handles_all_nan():
    gray = np.tile(np.linspace(10.0, 100.0, 10, dtype=np.float32), (10, 1))
    gray[:, 4] = np.nan
    img = ImageData("nan_line.npy", gray, "nan_line.npy", "float32", 10.0, 100.0)

    res = compute_line_profile(img, (0.0, 5.0), (9.0, 5.0), pixel_size_x_um=1.0, pixel_size_y_um=1.0, line_width_px=1)
    assert res is not None
    assert res.valid is True
    assert np.isnan(res.values[4])
    expected_vals = np.array([10.0, 20.0, 30.0, 40.0, 60.0, 70.0, 80.0, 90.0, 100.0])
    assert res.minimum == pytest.approx(float(np.min(expected_vals)))
    assert res.maximum == pytest.approx(float(np.max(expected_vals)))
    assert res.mean == pytest.approx(float(np.mean(expected_vals)))
    assert res.pv == pytest.approx(float(np.ptp(expected_vals)))
    assert np.isfinite(res.max_gradient)
    assert res.max_gradient == pytest.approx(10.0, abs=1e-4)

    # All-NaN profile must not raise and must report invalid state cleanly.
    all_nan = ImageData("all_nan.npy", np.full((10, 10), np.nan, dtype=np.float32), "all_nan.npy", "float32", 0.0, 0.0)
    res_invalid = compute_line_profile(all_nan, (0.0, 5.0), (9.0, 5.0))
    assert res_invalid is not None
    assert res_invalid.valid is False
    assert np.isnan(res_invalid.mean)
    assert np.isnan(res_invalid.max_gradient)


def test_diagnostics_frame_nav_and_arrow_keys_work_in_histogram_and_profile_tabs(tmp_path):
    import cv2
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QKeyEvent
    from PySide6.QtWidgets import QApplication
    from overlay_measure.batch_image_store import BatchImageRef
    from overlay_measure.ui_main import MainWindow

    app = QApplication.instance() or QApplication([])
    paths = []
    for idx, val in enumerate((40, 120, 200), start=1):
        p = tmp_path / f"img_{idx}.png"
        cv2.imwrite(str(p), np.full((64, 64), val, dtype=np.uint8))
        paths.append(p)

    window = MainWindow()
    try:
        window._set_combo_value(window.measurement_run_mode_combo, "Batch")
        window.batch_images["Mark1"]["upper"] = [BatchImageRef.from_path(str(p)) for p in paths]
        window._batch_detail_last_single_index = 1
        window._sync_current_mark_images()
        window._refresh_all_widgets()

        window.start_image_diagnostics()
        dialog = window._image_diagnostics_dialog
        assert dialog is not None
        assert not dialog.frame_nav_widget.isHidden()
        assert dialog.frame_index_label.text() == "1/3"

        # Tab 0 (Histogram): click next button -> switches to image 2
        dialog.set_active_tab(0)
        dialog.frame_next_btn.click()
        app.processEvents()
        assert dialog.frame_index_label.text() == "2/3"
        assert dialog._last_hist is not None
        assert dialog._last_hist.mean == pytest.approx(120.0, abs=1.0)

        # Tab 1 (Profile): Down arrow -> switches to image 3 and preserves custom profile line
        dialog.set_active_tab(1)
        dialog._line_start = (10.0, 20.0)
        dialog._line_end = (50.0, 20.0)
        ev_down = QKeyEvent(QKeyEvent.KeyPress, Qt.Key_Down, Qt.NoModifier)
        dialog.keyPressEvent(ev_down)
        app.processEvents()
        assert dialog.frame_index_label.text() == "3/3"
        assert dialog._line_start == (10.0, 20.0)
        assert dialog._last_profile is not None
        assert dialog._last_profile.mean == pytest.approx(200.0, abs=1.0)

        # Up / Left arrow -> back to image 2 and image 1
        dialog.keyPressEvent(QKeyEvent(QKeyEvent.KeyPress, Qt.Key_Up, Qt.NoModifier))
        app.processEvents()
        assert dialog.frame_index_label.text() == "2/3"
        dialog.keyPressEvent(QKeyEvent(QKeyEvent.KeyPress, Qt.Key_Left, Qt.NoModifier))
        app.processEvents()
        assert dialog.frame_index_label.text() == "1/3"
        dialog.close()
    finally:
        window.close()
        app.processEvents()
