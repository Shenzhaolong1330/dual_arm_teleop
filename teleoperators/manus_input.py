"""Read MANUS SDK Integrated skeletons and retarget them with the Wuji SDK."""

from __future__ import annotations

import logging
import math
import threading
import time
from collections.abc import Mapping, Sequence

import numpy as np

from robots.dual_flexiv_wuji.wuji_hand import WUJI_JOINT_NAMES, checked_joint_positions


logger = logging.getLogger(__name__)
SIDES = ("left", "right")
# MANUS raw node IDs in wrist, thumb, index, middle, ring, little-finger
# order. The vendor Wuji MANUS bridge uses these IDs and the same Y sign:
# https://github.com/wuji-technology/wuji-hand-teleop/blob/main/src/controller/controller/wujihand_node.py
MEDIAPIPE_TO_MANUS = (
    1, 22, 23, 24, 25, 3, 4, 5, 6, 8, 9, 10, 11,
    13, 14, 15, 16, 18, 19, 20, 21,
)


def manus_to_mediapipe(nodes: Mapping[int, Sequence[float]]) -> np.ndarray:
    """Convert a complete MANUS frame in meters to 21 wrist-relative landmarks."""
    try:
        keypoints = np.asarray([nodes[node_id] for node_id in MEDIAPIPE_TO_MANUS], dtype=np.float32)
    except KeyError as exc:
        raise ValueError(f"MANUS skeleton is missing required node {exc.args[0]}") from exc
    if keypoints.shape != (21, 3) or not np.isfinite(keypoints).all():
        raise ValueError("MANUS skeleton must contain 21 finite XYZ landmarks")
    keypoints -= keypoints[0].copy()
    keypoints[:, 1] *= -1.0
    palm_size = float(np.linalg.norm(keypoints[9]))
    finger_bones = np.linalg.norm(np.diff(keypoints[1:].reshape(5, 4, 3), axis=1), axis=2)
    if not 0.01 <= palm_size <= 0.25 or (finger_bones < 0.001).any() or (finger_bones > 0.12).any():
        raise ValueError("MANUS skeleton is degenerate or not in meters")
    return keypoints


class ManusRetargeter:
    """Bind unmirrored left and right MANUS gloves to independent Hand 2 sessions."""

    def __init__(
        self,
        *,
        left_glove_id: int | str | None = None,
        right_glove_id: int | str | None = None,
        max_frame_age_s: float = 0.25,
    ):
        if not math.isfinite(max_frame_age_s) or max_frame_age_s <= 0:
            raise ValueError("max_frame_age_s must be positive")
        self._expected_ids = {
            side: int(value, 0) if isinstance(value, str) else value
            for side, value in zip(SIDES, (left_glove_id, right_glove_id))
        }
        if left_glove_id is not None and self._expected_ids["left"] == self._expected_ids["right"]:
            raise ValueError("MANUS left and right glove IDs must be different")
        self._max_frame_age_s = max_frame_age_s
        self._lock = threading.Lock()
        self._glove_sides: dict[int, str] = {}
        self._selected_ids: dict[str, int] = {}
        self._frames: dict[int, tuple[float, np.ndarray]] = {}
        self._outputs: dict[str, tuple[float, np.ndarray]] = {}
        self._sessions = {}
        self._manus = None
        self._sdk = None
        self._initialized = False

    def connect(self) -> None:
        if self._initialized:
            return
        try:
            import manus_sdk
            import wuji_sdk
            from manus_sdk.generated._enums import AxisPolarity, AxisView, HandMotion, SDKReturnCode, Side
        except ImportError as exc:
            raise RuntimeError("MANUS requires the vendor MANUS Core 3.2 SDK Python package and wuji-sdk") from exc

        self._sessions = {
            side: wuji_sdk.RetargetSession.for_hand(
                wuji_sdk.HandModel.WujiHand2,
                side=wuji_sdk.Handedness.Left if side == "left" else wuji_sdk.Handedness.Right,
            )
            for side in SIDES
        }
        self._manus = manus_sdk
        self._sdk = manus_sdk.ManusSDK()
        self._success = SDKReturnCode.Success
        self._side_values = {Side.Left: "left", Side.Right: "right"}
        lib, ffi = manus_sdk.lib, manus_sdk.ffi
        try:
            self._check(lib.CoreSdk_InitializeIntegrated(), "initialize Integrated SDK")
            self._initialized = True
            coords = ffi.new("CoordinateSystemVUH*")
            coords.view = AxisView.XFromViewer
            coords.up = AxisPolarity.PositiveZ
            coords.handedness = Side.Right
            coords.unitScale = 1.0
            self._check(lib.CoreSdk_InitializeCoordinateSystemWithVUH(coords[0], True), "set skeleton frame")
            self._check(self._sdk.register_landscape_callback(self._on_landscape), "register glove inventory")
            self._check(self._sdk.register_raw_skeleton_callback(self._on_skeleton), "register skeleton callback")
            self._check(lib.CoreSdk_LookForHosts(1, False), "discover Integrated host")
            count = ffi.new("uint32_t*")
            self._check(lib.CoreSdk_GetNumberOfAvailableHostsFound(count), "count Integrated hosts")
            if count[0] != 1:
                raise RuntimeError(f"Expected one MANUS Integrated host, found {count[0]}")
            hosts = ffi.new("ManusHost[]", 1)
            self._check(lib.CoreSdk_GetAvailableHostsFound(hosts, 1), "get Integrated host")
            self._check(lib.CoreSdk_ConnectToHost(hosts[0]), "connect to Integrated host")
            # Like the vendor Wuji MANUS bridge, keep wrist motion out of
            # finger retargeting. Quest controls the arm/wrist.
            self._check(lib.CoreSdk_SetRawSkeletonHandMotion(HandMotion.None_), "disable skeleton wrist motion")
            deadline = time.monotonic() + 5.0
            while True:
                try:
                    self.read_targets()
                    return
                except TimeoutError as exc:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(
                            "No fresh complete skeletons from both MANUS gloves; check glove pairing, calibration and SDK license"
                        ) from exc
                    time.sleep(0.02)
        except BaseException:
            try:
                self.disconnect()
            except Exception:
                logger.exception("Could not clean up MANUS SDK initialization")
            raise

    def _check(self, result: int, operation: str) -> None:
        if result != self._success:
            raise RuntimeError(f"MANUS failed to {operation} (SDK return code {result})")

    def _on_landscape(self, landscape) -> None:
        devices = landscape.gloveDevices
        inventory = {
            int(glove.id): self._side_values[glove.side]
            for glove in (devices.gloves[i] for i in range(min(devices.gloveCount, 32)))
            if glove.side in self._side_values
        }
        with self._lock:
            self._glove_sides = inventory

    def _on_skeleton(self, stream) -> None:
        lib, ffi = self._manus.lib, self._manus.ffi
        received = time.monotonic()
        frames = {}
        for index in range(min(stream.skeletonsCount, 32)):
            info = ffi.new("RawSkeletonInfo*")
            if lib.CoreSdk_GetRawSkeletonInfo(index, info) != self._success:
                continue
            if not 21 <= info.nodesCount <= 128:
                continue
            raw = ffi.new("SkeletonNode[]", info.nodesCount)
            if lib.CoreSdk_GetRawSkeletonData(index, raw, info.nodesCount) != self._success:
                continue
            nodes = {
                int(node.id): (node.transform.position.x, node.transform.position.y, node.transform.position.z)
                for node in (raw[i] for i in range(info.nodesCount))
            }
            if len(nodes) != info.nodesCount:
                continue
            try:
                points = manus_to_mediapipe(nodes)
            except ValueError:
                continue
            frames[int(info.gloveId)] = received, points
        with self._lock:
            self._frames.update(frames)

    def read_targets(self) -> dict[str, float]:
        if not self._initialized:
            raise RuntimeError("MANUS SDK is disconnected")
        with self._lock:
            now = time.monotonic()
            selected = {}
            for side in SIDES:
                expected = self._expected_ids[side]
                candidates = [
                    glove_id for glove_id, glove_side in self._glove_sides.items()
                    if glove_side == side and (expected is None or glove_id == expected)
                ]
                if len(candidates) > 1:
                    raise RuntimeError(f"Multiple MANUS {side} gloves; configure the required glove ID")
                if not candidates:
                    raise TimeoutError(f"MANUS {side} glove is not connected")
                glove_id = candidates[0]
                if self._selected_ids.get(side, glove_id) != glove_id:
                    raise RuntimeError(f"MANUS {side} glove changed during the session")
                frame = self._frames.get(glove_id)
                if frame is None or now - frame[0] > self._max_frame_age_s:
                    raise TimeoutError(f"No fresh, complete MANUS {side} hand frame")
                self._selected_ids[side] = glove_id
                selected[side] = frame

        action = {}
        for side, (when, points) in selected.items():
            previous = self._outputs.get(side)
            if previous is None or previous[0] != when:
                angles = checked_joint_positions(self._sessions[side].step(points))
                self._outputs[side] = when, angles
            else:
                angles = previous[1]
            action.update({f"{side}_hand_{name}": float(value) for name, value in zip(WUJI_JOINT_NAMES, angles)})
        return action

    get_action = read_targets

    def disconnect(self) -> None:
        try:
            if self._initialized:
                self._check(self._manus.lib.CoreSdk_ShutDown(), "shut down Integrated SDK")
        finally:
            self._initialized = False
            self._sessions.clear()
            self._outputs.clear()
            self._selected_ids.clear()
            with self._lock:
                self._frames.clear()
                self._glove_sides.clear()
            self._sdk = self._manus = None
