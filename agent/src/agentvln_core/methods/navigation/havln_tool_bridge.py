from __future__ import annotations

import base64
import io

import numpy as np

from agentvln_core.backends.habitat.simulator.motion import (
    HabitatAdapterNavigationMixin,
)


class HAVLNDepthBridge(HabitatAdapterNavigationMixin):
    """将缓存的 HA-VLN 深度观测适配为感知工具的深度接口。"""

    def __init__(self):
        self.invalidate()

    def invalidate(self):
        self.depth = None
        self.observation_id = None

    def bind(self, encoded, info, camera_info, rgb_size, observation_id):
        """绑定一帧真实观测，转换深度单位，不执行环境动作。"""
        self.invalidate()

        raw_bytes = base64.b64decode(encoded, validate=True)
        raw = np.load(io.BytesIO(raw_bytes), allow_pickle=False)

        if raw.ndim == 3 and raw.shape[-1] == 1:
            raw = raw[..., 0]

        if raw.ndim != 2 or min(raw.shape) < 3:
            raise ValueError("Depth must be HxW or HxWx1")

        raw = raw.astype(np.float32)
        lo, hi = float(info["min_depth"]), float(info["max_depth"])

        if not (np.isfinite([lo, hi]).all() and 0 <= lo < hi):
            raise ValueError("Invalid depth range")

        normalized = info["normalized"]
        if not isinstance(normalized, bool):
            raise ValueError(
                "depth_info.normalized must be a JSON boolean"
            )

        if normalized:
            valid = np.isfinite(raw) & (raw > 0) & (raw <= 1)
            meters = lo + raw * (hi - lo)
        else:
            valid = np.isfinite(raw) & (raw > lo) & (raw <= hi)
            meters = raw.copy()

        # 下限读数和无效读数按未知处理，避免误认为可通行。
        self.depth = np.where(valid, meters, np.nan).astype(np.float32)
        self.camera_info = camera_info
        self.rgb_size = tuple(rgb_size)
        self.observation_id = observation_id

        return raw_bytes

    def _require_session(self, session_id):
        # 原版 _query_depth 会调用此方法；这里使用已绑定观测。
        if self.depth is None:
            raise ValueError("Call havln_observe first")
        return self

    def _get_depth_array(self, session):
        # 替换原版从 Habitat-Sim 读取深度的部分。
        self._require_session(None)
        return self.depth

    def _check_rgb_alignment(self):
        if not isinstance(self.camera_info, dict):
            raise ValueError(
                "RGB depth query requires camera_info in snapshot"
            )

        rgb = self.camera_info["rgb"]
        dep = self.camera_info["depth"]
        rw, rh = self.rgb_size
        dh, dw = self.depth.shape

        if (int(rgb["width"]), int(rgb["height"])) != (rw, rh):
            raise ValueError("RGB size does not match camera_info")

        if (int(dep["width"]), int(dep["height"])) != (dw, dh):
            raise ValueError("Depth size does not match camera_info")

        if not np.isclose(rw / rh, dw / dh):
            raise ValueError("RGB and depth aspect ratios must match")

        if not np.isclose(float(rgb["hfov"]), float(dep["hfov"])):
            raise ValueError("RGB and depth HFOV must match")

        for key in ("position", "orientation"):
            a = np.asarray(rgb[key], dtype=float)
            b = np.asarray(dep[key], dtype=float)

            if (
                a.shape != (3,)
                or b.shape != (3,)
                or not np.allclose(a, b)
            ):
                raise ValueError(
                    "RGB and depth must have the same " + key
                )

    def call(self, action, payload=None):
        """兼容原版三个深度 Tool 使用的 bridge.call()。"""
        self._require_session(None)
        payload = dict(payload or {})

        if action == "query_depth":
            if payload.get("coordinate_space", "rgb") == "rgb":
                self._check_rgb_alignment()
                payload["rgb_width"], payload["rgb_height"] = self.rgb_size

            # 完整复用原版点查询、bbox 查询和像素映射。
            result = self._query_depth(None, payload)

        elif action in {"depth_grid", "analyze_depth"}:
            clearance = float(payload.get("clearance_threshold", 0.5))

            if not np.isfinite(clearance) or clearance <= 0:
                raise ValueError(
                    "clearance_threshold must be positive meters"
                )

            if action == "depth_grid":
                rows = payload.get("rows", 5)
                cols = payload.get("cols", 5)
                h, w = self.depth.shape

                if (
                    type(rows) is not int
                    or type(cols) is not int
                    or not 1 <= rows <= min(10, h)
                    or not 1 <= cols <= min(10, w)
                ):
                    raise ValueError(
                        "rows/cols must be integers in 1..10 "
                        "and fit the frame"
                    )

                # 复用原版网格划分、min/mean/clear 计算。
                result = self._depth_grid_from_array(
                    self.depth, rows, cols, clearance
                )
            else:
                # 复用原版左、中、右区域分析。
                result = self._analyze_depth_array(
                    self.depth, clearance
                )
                result["image_shape"] = list(self.depth.shape)

        else:
            raise ValueError(
                "Unsupported read-only depth action: " + action
            )

        result["observation_id"] = self.observation_id
        result["valid_fraction"] = float(
            np.isfinite(self.depth).mean()
        )

        # 替换原版包含 get_panorama 提示的说明。
        result["note"] = (
            "Current forward camera only. Depth is in meters; "
            "invalid readings are unknown. clear/recommended_action "
            "are depth statistics, not a guarantee of traversability. "
            "Max-range readings may be clipped."
        )
        result.pop("depth_unit", None)
        result.pop("image_shape", None)
        result.pop("rgb_metadata", None)

        return result