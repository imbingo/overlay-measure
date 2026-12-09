from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from overlay_measure.cmm_point_cloud import (
    is_cmm_point_cloud_text_file,
    load_cmm_point_cloud_image,
    rescale_cmm_image_unit,
)
from overlay_measure.image_loader import is_supported_text_data_file, load_image
from overlay_measure.measurement_service import detect_manual_roi
from overlay_measure.models import DetectionParams, MeasurementConfig, Roi
from overlay_measure.overlay_calculator import calculate_overlay
from overlay_measure.ui_main import MainWindow


def _app() -> QApplication:
    return QApplication.instance() or QApplication([])


def _make_hole_points(cx: float, cy: float, r: float, z: float, n: int = 36, outlier: tuple[int, float] | None = None) -> np.ndarray:
    ang = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    rad = np.full(n, r, dtype=np.float64)
    if outlier is not None:
        rad[outlier[0]] += outlier[1]
    return np.column_stack([cx + rad * np.cos(ang), cy + rad * np.sin(ang), np.full(n, z, dtype=np.float64)])


def test_cmm_parser_supports_xyz_point_id_header_and_rejects_prose(tmp_path):
    # Standard X Y Z with mm header
    pts = _make_hole_points(10.0, 20.0, 2.5, -1.5, n=12)
    p_mm = tmp_path / "hole_mm.txt"
    np.savetxt(p_mm, pts, fmt="%.6f", delimiter="\t", header="X(mm)\tY(mm)\tZ(mm)")
    assert is_cmm_point_cloud_text_file(p_mm) is True
    img_mm = load_image(str(p_mm))
    assert img_mm.point_cloud is not None
    assert img_mm.point_cloud.source_unit == "mm"
    assert len(img_mm.point_cloud.points_xy_um) == 12
    assert img_mm.point_cloud.points_xy_um[0, 0] == pytest.approx(12500.0, abs=1e-2)

    # Leading point-ID column with um header
    p_id = tmp_path / "hole_um.txt"
    lines = ["PointID X(um) Y(um) Z(um)"]
    for idx, (x, y, z) in enumerate(pts, start=1):
        lines.append(f"P{idx} {x * 1000.0:.3f} {y * 1000.0:.3f} {z * 1000.0:.3f}")
    p_id.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert is_cmm_point_cloud_text_file(p_id) is True
    img_um = load_image(str(p_id))
    assert img_um.point_cloud is not None
    assert img_um.point_cloud.source_unit == "um"
    assert img_um.point_cloud.points_xy_um[0, 0] == pytest.approx(12500.0, abs=1e-2)

    # Prose README must be rejected
    readme = tmp_path / "README.txt"
    readme.write_text("SOMA CMM demo instructions\nLine 2\nLine 3\n", encoding="utf-8")
    assert is_cmm_point_cloud_text_file(readme) is False
    assert is_supported_text_data_file(readme) is False
    assert load_cmm_point_cloud_image(readme) is None


def test_cmm_dual_file_and_single_file_overlay_with_ransac_outlier_rejection(tmp_path):
    # Dual-file overlay: lower shifted by (+4.2 um, +2.8 um), each with a 25 um burr outlier
    up_pts = _make_hole_points(10.0000, 20.0000, 2.5000, -1.5, n=36, outlier=(5, 0.025))
    lo_pts = _make_hole_points(10.0042, 20.0028, 2.5000, -3.0, n=36, outlier=(17, -0.025))
    p_up = tmp_path / "upper.txt"
    p_lo = tmp_path / "lower.txt"
    np.savetxt(p_up, up_pts, fmt="%.6f", delimiter="\t", header="X(mm)\tY(mm)\tZ(mm)")
    np.savetxt(p_lo, lo_pts, fmt="%.6f", delimiter="\t", header="X(mm)\tY(mm)\tZ(mm)")

    img_up = load_image(str(p_up))
    img_lo = load_image(str(p_lo))
    cfg = MeasurementConfig()
    params = DetectionParams(use_ransac=True)
    img_up.point_cloud.ransac_threshold_um = 4.0
    img_lo.point_cloud.ransac_threshold_um = 4.0
    roi_full = Roi(20, 20, 760, 760, roi_type="Circle")

    det_up = detect_manual_roi("Mark1", "upper", img_up, roi_full, params, cfg)
    det_lo = detect_manual_roi("Mark1", "lower", img_lo, roi_full, params, cfg)
    ov = calculate_overlay("Mark1", det_up, det_lo, cfg)

    assert det_up.edge_point_count == 35
    assert len(det_up.rejected_points) == 1
    assert det_lo.edge_point_count == 35
    assert len(det_lo.rejected_points) == 1
    assert det_up.diameter_um == pytest.approx(5000.0, abs=0.05)
    assert ov.delta_x_um == pytest.approx(4.2, abs=0.05)
    assert ov.delta_y_um == pytest.approx(2.8, abs=0.05)

    # Single-file dual concentric holes with Annulus + Circle ROIs
    outer = _make_hole_points(10.0000, 20.0000, 2.5000, -1.5, n=36, outlier=(3, 0.030))
    inner = _make_hole_points(10.0042, 20.0028, 1.2000, -3.0, n=36, outlier=(11, -0.030))
    p_both = tmp_path / "dual_holes.txt"
    np.savetxt(p_both, np.vstack([outer, inner]), fmt="%.6f", delimiter="\t", header="X(mm)\tY(mm)\tZ(mm)")

    img_both = load_image(str(p_both))
    roi_outer = Roi(80, 80, 640, 640, roi_type="Annulus", inner_ratio=0.70)
    roi_inner = Roi(200, 200, 400, 400, roi_type="Circle")
    d_out = detect_manual_roi("Mark1", "upper", img_both, roi_outer, params, cfg)
    d_in = detect_manual_roi("Mark1", "lower", img_both, roi_inner, params, cfg)
    ov_single = calculate_overlay("Mark1", d_out, d_in, cfg)

    assert d_out.diameter_um == pytest.approx(5000.0, abs=0.05)
    assert d_in.diameter_um == pytest.approx(2400.0, abs=0.05)
    assert ov_single.delta_x_um == pytest.approx(4.2, abs=0.05)
    assert ov_single.delta_y_um == pytest.approx(2.8, abs=0.05)


def test_cmm_unit_switching_and_approximate_line_fit(tmp_path):
    # Horizontal line at y = 5.0 (no header -> defaults to mm -> 5000 um; switching to um -> 5.0 um)
    xs = np.linspace(0.0, 10.0, 20)
    ys = np.full_like(xs, 5.0)
    ys[10] = 5.05  # outlier
    p_line = tmp_path / "line_pts.txt"
    np.savetxt(p_line, np.column_stack([xs, ys]), fmt="%.6f")

    img = load_image(str(p_line))
    assert img.point_cloud is not None
    assert img.point_cloud.source_unit == "mm"

    cfg = MeasurementConfig()
    roi = Roi(10, 10, 780, 780, roi_type="Approximate Line")
    img.point_cloud.ransac_threshold_um = 5.0
    det_mm = detect_manual_roi("Mark1", "upper", img, roi, DetectionParams(use_ransac=True), cfg)
    assert det_mm.fitting_mode == "Line"
    assert det_mm.center_y_um == pytest.approx(5000.0, abs=0.1)
    assert len(det_mm.rejected_points) == 1

    # Switch to um mode
    changed = rescale_cmm_image_unit(img, "um")
    assert changed is True
    assert img.point_cloud.source_unit == "um"
    det_um = detect_manual_roi("Mark1", "upper", img, roi, DetectionParams(use_ransac=False), cfg)
    assert det_um.center_y_um == pytest.approx(5.0025, abs=0.01)


def test_cmm_ui_shows_cmm_controls_disables_image_controls_and_batch_scans_cmm(tmp_path):
    # Batch folder scan should include CMM .txt with header and skip README.txt
    pts = _make_hole_points(10.0, 20.0, 2.5, -1.5, n=12)
    p_cmm = tmp_path / "cmm_01.txt"
    np.savetxt(p_cmm, pts, fmt="%.6f", delimiter="\t", header="X(mm)\tY(mm)\tZ(mm)")
    (tmp_path / "README.txt").write_text("notes only\n", encoding="utf-8")
    p_png = tmp_path / "opt_01.png"
    cv2.imwrite(str(p_png), np.full((32, 32), 120, dtype=np.uint8))

    collected = [Path(p).name for p in MainWindow._collect_batch_paths(str(tmp_path), recursive=False)]
    assert collected == ["cmm_01.txt", "opt_01.png"]

    app = _app()
    window = MainWindow()
    try:
        # Normal optical image: CMM panel hidden, image controls enabled
        window._set_image_for_layer("Mark1", "upper", load_image(str(p_png)), "manual")
        window._sync_current_mark_images()
        window._refresh_all_widgets()
        assert window.cmm_param_group.isVisible() is False
        assert window.sigma_spin.isEnabled() is True
        assert window.pixel_x_spin.isEnabled() is True

        # Load CMM point cloud: CMM panel shown, image edge controls disabled
        window._set_image_for_layer("Mark1", "upper", load_image(str(p_cmm)), "manual")
        window._sync_current_mark_images()
        window._refresh_all_widgets()
        assert window.cmm_param_group.isHidden() is False
        assert window.sigma_spin.isEnabled() is False
        assert window.canny_low_spin.isEnabled() is False
        assert window.pixel_x_spin.isEnabled() is False
        assert window.ransac_check.isEnabled() is True

        # Switch unit in UI combo updates loaded CMM image immediately
        window._set_combo_value(window.cmm_unit_combo, "um")
        assert window.upper_image.point_cloud.source_unit == "um"
    finally:
        window.close()
        app.processEvents()


def test_cmm_relative_overlay_header_units_large_coords_and_shapes(tmp_path):
    from overlay_measure.cmm_point_cloud import _detect_unit_from_header
    from overlay_measure.overlay_calculator import calculate_relative_overlay

    # Header unit detection must not confuse "CMM" with "mm" or "datum"/"column" with "um"
    assert _detect_unit_from_header(["# CMM point cloud (um)"]) == "um"
    assert _detect_unit_from_header(["# CMM data unit: um"]) == "um"
    assert _detect_unit_from_header(["# datum column number"]) == "mm"
    assert _detect_unit_from_header(["# comment X(mm) Y(mm)"]) == "mm"

    # Dual-file CMM with large machine coordinates (500 mm) and deliberately tiny optical pixel_size_x_um=0.25
    up_pts = _make_hole_points(500.0000, 300.0000, 2.5000, -1.0, n=36)
    lo_pts = _make_hole_points(500.0125, 299.9915, 1.8000, -2.0, n=36)
    p_up = tmp_path / "cmm_large_up.txt"
    p_lo = tmp_path / "cmm_large_lo.txt"
    np.savetxt(p_up, up_pts, fmt="%.6f", delimiter="\t", header="X(mm)\tY(mm)\tZ(mm)")
    np.savetxt(p_lo, lo_pts, fmt="%.6f", delimiter="\t", header="X(mm)\tY(mm)\tZ(mm)")

    img_up = load_image(str(p_up))
    img_lo = load_image(str(p_lo))
    cfg = MeasurementConfig(mode="Dual Image", pixel_size_x_um=0.25, pixel_size_y_um=0.25)
    params_lsq = DetectionParams(use_ransac=False)
    roi_full = Roi(10, 10, 780, 780, roi_type="Circle")

    det_up = detect_manual_roi("Mark1", "upper", img_up, roi_full, params_lsq, cfg)
    det_lo = detect_manual_roi("Mark1", "lower", img_lo, roi_full, params_lsq, cfg)
    assert det_up.diameter_um == pytest.approx(5000.0, abs=1e-3)
    assert det_lo.diameter_um == pytest.approx(3600.0, abs=1e-3)
    assert det_up.shape_params["maximum_diameter_um"] == pytest.approx(5000.0, abs=1e-2)

    rel_dual = calculate_relative_overlay("Mark1", det_up, det_lo, cfg)
    assert rel_dual.delta_x_um == pytest.approx(12.5, abs=1e-2)
    assert rel_dual.delta_y_um == pytest.approx(-8.5, abs=1e-2)

    # Single-file CMM relative overlay (must ignore optical pixel_size_x_um=0.25)
    outer = _make_hole_points(100.0000, 200.0000, 2.5000, 0.0, n=36)
    inner = _make_hole_points(100.0063, 200.0041, 1.0000, 0.0, n=36)
    p_single = tmp_path / "cmm_single_rel.txt"
    np.savetxt(p_single, np.vstack([outer, inner]), fmt="%.6f", delimiter="\t", header="X(mm)\tY(mm)\tZ(mm)")
    img_s = load_image(str(p_single))
    cfg_s = MeasurementConfig(mode="Single Image", pixel_size_x_um=0.25, pixel_size_y_um=0.25)
    d_ref = detect_manual_roi("Mark1", "upper", img_s, Roi(80, 80, 640, 640, roi_type="Annulus", inner_ratio=0.70), params_lsq, cfg_s)
    d_tgt = detect_manual_roi("Mark1", "lower", img_s, Roi(200, 200, 400, 400, roi_type="Circle"), params_lsq, cfg_s)
    rel_single = calculate_relative_overlay("Mark1", d_ref, d_tgt, cfg_s)
    assert rel_single.delta_x_um == pytest.approx(6.3, abs=1e-2)
    assert rel_single.delta_y_um == pytest.approx(4.1, abs=1e-2)

    # Ellipse, Rectangle, and Robust Center must not fail with AttributeError
    for roi_type in ("Ellipse", "Robust Center"):
        det_shape = detect_manual_roi("Mark1", "upper", img_up, Roi(10, 10, 780, 780, roi_type=roi_type), params_lsq, cfg)
        assert det_shape.center_x_um == pytest.approx(500000.0, abs=0.5)
        assert det_shape.center_y_um == pytest.approx(300000.0, abs=0.5)
    det_rect = detect_manual_roi(
        "Mark1", "upper", img_up, Roi(10, 10, 780, 780, roi_type="Rectangle"),
        DetectionParams(use_ransac=False, fitting_mode="Rectangle"), cfg,
    )
    assert det_rect.center_x_um == pytest.approx(500000.0, abs=1.0)

