"""Atomic export helpers for Z-stack projections, Sensofar fused overlays, height maps, and CSV reports."""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
import pandas as pd

from .models import FocusAnalysisResult, HeightMapResult
from .rendering import RenderedTopography


def export_zstack_bundle(
    output_dir: str | Path,
    *,
    height_result: Optional[HeightMapResult] = None,
    rendered: Optional[RenderedTopography] = None,
    focus_result: Optional[FocusAnalysisResult] = None,
    drift_rows: Optional[List[dict]] = None,
) -> List[Path]:
    """Export available Z-stack images and CSV tables into output_dir."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []

    if height_result is not None:
        if height_result.projection is not None and height_result.projection.image.size:
            proj = height_result.projection.image
            p_path = out / f"zstack_{height_result.projection.kind}.tif"
            # Preserve 16-bit / float32 lossless TIFF where possible
            arr = proj.astype(np.float32) if proj.dtype not in (np.uint8, np.uint16) else proj
            ok, buf = cv2.imencode(".tif", arr)
            if ok:
                buf.tofile(str(p_path))
                written.append(p_path)

        h_csv = out / "zstack_height_map_um.csv"
        pd.DataFrame(height_result.height_map).to_csv(h_csv, index=False, header=False)
        written.append(h_csv)

        r_csv = out / "zstack_residual_map_um.csv"
        pd.DataFrame(height_result.residual_map).to_csv(r_csv, index=False, header=False)
        written.append(r_csv)

        s_csv = out / "zstack_topography_stats.csv"
        pd.DataFrame([height_result.statistics]).to_csv(s_csv, index=False, encoding="utf-8-sig")
        written.append(s_csv)

    if rendered is not None and rendered.rgb.size:
        fused_path = out / "zstack_sensofar_overlay.png"
        bgr = cv2.cvtColor(rendered.rgb, cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".png", bgr)
        if ok:
            buf.tofile(str(fused_path))
            written.append(fused_path)

    if focus_result is not None and focus_result.rows:
        f_csv = out / "zstack_focus_layers.csv"
        pd.DataFrame(focus_result.rows).to_csv(f_csv, index=False, encoding="utf-8-sig")
        written.append(f_csv)

    if drift_rows:
        d_csv = out / "zstack_center_drift.csv"
        pd.DataFrame(drift_rows).to_csv(d_csv, index=False, encoding="utf-8-sig")
        written.append(d_csv)

    return written
