"""Unicode-safe Z-stack discovery, grayscale reading, and strict ZEN MIP projection."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from .models import DatasetIdentity


SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def natural_key(value: str) -> list[object]:
    return [int(part) if part.isdigit() else part.casefold() for part in re.split(r"(\d+)", value)]


def read_gray(path: str | Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        raise ValueError(f"图像文件为空：{path}")
    image = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"无法读取图像：{path}")
    if image.ndim == 3:
        if image.dtype not in (np.uint8, np.uint16, np.float32):
            image = image.astype(np.float32)
        if image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
        elif image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            raise ValueError(f"不支持的通道数：{image.shape[2]}")
    return np.asarray(image)


def compute_zen_mip(paths: Sequence[Path | str]) -> np.ndarray:
    """Return strict full-resolution max-Z projection I_MIP(x,y) = max_z I(x,y,z)."""
    projection = None
    for path in paths:
        image = read_gray(path)
        if projection is None:
            projection = image.copy()
        else:
            if image.shape != projection.shape:
                raise ValueError(f"图像尺寸不一致：{path}")
            np.maximum(projection, image, out=projection)
    if projection is None:
        raise ValueError("Z-stack 为空，无法生成 MIP。")
    return projection


def discover_zstack_from_paths(paths: Sequence[str | Path], label: str = "主页面批量图") -> DatasetIdentity:
    resolved = tuple(
        sorted(
            (Path(p).resolve() for p in paths if Path(p).is_file() and Path(p).suffix.lower() in SUPPORTED_EXTENSIONS),
            key=lambda p: natural_key(p.name),
        )
    )
    if len(resolved) < 2:
        raise ValueError("至少需要两张受支持的图像文件（tif/png/jpg/bmp）才能组成 Z-stack。")
    first = read_gray(resolved[0])
    digest = hashlib.sha256()
    for path in resolved:
        image = read_gray(path)
        if image.shape != first.shape:
            raise ValueError(f"图像尺寸不一致：{path.name} 为 {image.shape}，预期 {first.shape}")
        digest.update(path.name.encode("utf-8"))
        digest.update(str(path.stat().st_size).encode("ascii"))
        with path.open("rb") as stream:
            digest.update(stream.read(65536))
    root = resolved[0].parent if resolved else Path(label)
    return DatasetIdentity(root, resolved, (int(first.shape[0]), int(first.shape[1])), str(first.dtype), digest.hexdigest())


def discover_zstack(directory: str | Path) -> DatasetIdentity:
    root = Path(directory).resolve()
    if not root.is_dir():
        raise ValueError(f"目录不存在：{directory}")
    paths = tuple(p for p in root.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS)
    if len(paths) < 2:
        raise ValueError("文件夹中至少需要两张受支持的 Z-stack 图像（tif/png/jpg/bmp）。")
    return discover_zstack_from_paths(paths, label=root.name)
