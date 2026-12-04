from __future__ import annotations

import os
import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from overlay_measure.models import DetectionParams, ImageData, MeasurementConfig, Roi
from overlay_measure.parameter_repeatability import (
    applicable_sweep_fields,
    run_batch_auto_tune,
    run_parameter_repeatability_sweep,
)
from overlay_measure.ui_main import MainWindow
from overlay_measure.ui_parameter_comparison import ParameterComparisonDialog


def _repeated_mark_images(count: int = 5, *, noise_sigma: float = 5.0) -> tuple[list[ImageData], Roi, MeasurementConfig]:
    h = w = 160
    cx, cy, r0 = 80.0, 80.0, 34.0
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    r = np.hypot(xx - cx, yy - cy)
    clean = 170.0 - 110.0 / (1.0 + np.exp(np.clip((r - r0) / 1.4, -40.0, 40.0)))
    rng = np.random.default_rng(123)
    images = []
    for i in range(count):
        noisy = np.clip(np.rint(clean + rng.normal(0.0, noise_sigma, size=(h, w))), 0, 255).astype(np.float32)
        images.append(
            ImageData(
                path=f"shot_{i + 1:02d}.png",
                gray=noisy,
                display_name=f"shot_{i + 1:02d}.png",
                source_dtype="uint8",
                source_min=float(noisy.min()),
                source_max=float(noisy.max()),
            )
        )
    roi = Roi(cx - 48.0, cy - 48.0, 96.0, 96.0, roi_type="Caliper Circle", inner_ratio=0.45, caliper_count=64)
    cfg = MeasurementConfig(mode="Single Image", pixel_size_x_um=0.1, pixel_size_y_um=0.1)
    return images, roi, cfg


def test_applicable_sweep_fields_respects_roi_type():
    cal_fields = [f for f, _ in applicable_sweep_fields("Caliper Circle")]
    assert "gaussian_sigma_px" in cal_fields
    assert "min_gradient" in cal_fields
    assert "canny_low" not in cal_fields

    ann_fields = [f for f, _ in applicable_sweep_fields("Annulus")]
    assert "canny_low" in ann_fields
    assert "canny_high" in ann_fields


def test_parameter_repeatability_sweep_and_safe_auto_tune():
    images, roi, cfg = _repeated_mark_images(5, noise_sigma=6.0)
    base_params = DetectionParams(gaussian_sigma_px=0.5, min_gradient=5.0, residual_limit_px=2.0, min_edge_points=16)

    sweep = run_parameter_repeatability_sweep(
        images, roi, base_params, cfg, "gaussian_sigma_px", [0.5, 1.0, 1.5, 2.0]
    )
    assert len(sweep.points) == 4
    assert sweep.best_index is not None
    best = sweep.points[sweep.best_index]
    assert best.ok_all is True
    assert best.valid_count == 5
    assert np.isfinite(best.sigma3_x_um) and np.isfinite(best.sigma3_y_um)
    assert "★ 推荐" in sweep.recommendation_text

    tune = run_batch_auto_tune(images, roi, base_params, cfg)
    assert tune.tuned_metrics.ok_all is True
    assert tune.tuned_metrics.score <= tune.baseline_metrics.score + 1e-9
    # Guardrail: edge points retained >= 70% of baseline
    assert tune.tuned_metrics.mean_edge_points >= 0.70 * tune.baseline_metrics.mean_edge_points
    # Original base_params is untouched
    assert base_params.gaussian_sigma_px == 0.5


def test_mainwindow_batch_reuse_in_both_exposure_sweep_and_parameter_comparison():
    app = QApplication.instance() or QApplication([])
    images, roi, _ = _repeated_mark_images(4, noise_sigma=4.0)
    window = MainWindow()
    try:
        window.marks["Mark1"].add_roi("upper", roi)
        window._set_image_for_layer("Mark1", "upper", images[0], "single")
        window.batch_images["Mark1"]["upper"] = list(images)
        window._sync_current_mark_images()

        # 1. Verify deduplicated menu names & removed duplicate sidebar button
        assert window.image_diagnostics_action.text() == "图像质量与曝光诊断"
        assert window.soma_diagnostics_action.text() == "上下层轮廓对比"
        assert not hasattr(window, "image_diagnostics_btn")

        # 2. Exposure Sweep reuses MainWindow batch images directly
        window.start_image_diagnostics()
        diag = window._image_diagnostics_dialog
        assert diag is not None
        assert not diag.sweep_use_batch_btn.isHidden()
        assert "4 张" in diag.sweep_use_batch_btn.text()
        diag.load_batch_exposure_sweep()
        app.processEvents()
        assert diag._sweep_summary is not None
        assert len(diag._sweep_summary.points) == 4
        diag.close()

        # 3. ParameterComparisonDialog repeatability panel reuses MainWindow batch images
        orig_sigma = window.params.gaussian_sigma_px
        dlg = ParameterComparisonDialog(window)
        try:
            dlg.show()
            app.processEvents()
            dlg.set_comparison_mode(1)
            app.processEvents()
            panel = dlg.repeatability_panel
            assert not panel.use_batch_btn.isHidden()
            assert "4 张" in panel.use_batch_btn.text()

            panel.load_from_main_batch()
            assert len(panel._images) == 4
            assert panel.run_sweep_btn.isEnabled()
            assert panel.autotune_btn.isEnabled()

            # Run synchronous sweep via engine and push into UI handler to verify point click -> preview sync
            res = run_parameter_repeatability_sweep(
                panel._images, dlg.source.roi, dlg.preview_params(), dlg.source.config,
                "gaussian_sigma_px", [0.6, 1.2, 1.8],
            )
            panel._on_sweep_done(res)
            panel._on_point_selected(2)
            app.processEvents()
            assert pytest.approx(dlg.controls["gaussian_sigma_px"].value(), abs=1e-4) == 1.8
            # MainWindow formal params must NOT be mutated until user clicks Apply
            assert window.params.gaussian_sigma_px == orig_sigma
        finally:
            dlg.close()
    finally:
        window.close()
