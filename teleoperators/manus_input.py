"""Read MANUS SDK Integrated skeletons and retarget them with the Wuji SDK."""

from __future__ import annotations

import logging
import math
import threading
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from robots.dual_flexiv_wuji.wuji_hand import WUJI_JOINT_NAMES, checked_joint_positions


logger = logging.getLogger(__name__)
SIDES = ("left", "right")


def _landmark_roles(chain, joint) -> tuple[tuple[int, int], ...]:
    """MANUS SDK chain/joint roles in MediaPipe wrist-to-pinky order."""
    thumb = (joint.Metacarpal, joint.Proximal, joint.Distal, joint.Tip)
    fingers = (joint.Proximal, joint.Intermediate, joint.Distal, joint.Tip)
    return (
        (chain.Hand, joint.Invalid),
        *((chain.FingerThumb, role) for role in thumb),
        *((finger, role) for finger in (
            chain.FingerIndex, chain.FingerMiddle, chain.FingerRing, chain.FingerPinky,
        ) for role in fingers),
    )


def _landmark_order(nodes, roles: Sequence[tuple[int, int]], side: int) -> tuple[int, ...]:
    by_role = {}
    for node in nodes:
        role = (int(node.chainType), int(node.fingerJointType))
        if node.side != side or role not in roles:
            continue
        if role in by_role:
            raise ValueError(f"MANUS hierarchy duplicates landmark role {role}")
        by_role[role] = int(node.nodeId)
    try:
        order = tuple(by_role[role] for role in roles)
    except KeyError as exc:
        raise ValueError(f"MANUS hierarchy is missing landmark role {exc.args[0]}") from exc
    if len(set(order)) != len(order):
        raise ValueError("MANUS hierarchy assigns one node to multiple landmarks")
    return order


def manus_to_mediapipe(nodes: Mapping[int, Sequence[float]], node_order: Sequence[int]) -> np.ndarray:
    """Convert metric MANUS points to a wrist-relative MediaPipe array."""
    try:
        keypoints = np.asarray([nodes[node_id] for node_id in node_order], dtype=np.float32)
    except KeyError as exc:
        raise ValueError(f"MANUS skeleton is missing required node {exc.args[0]}") from exc
    if keypoints.shape != (21, 3) or not np.isfinite(keypoints).all():
        raise ValueError("MANUS skeleton must contain 21 finite XYZ landmarks")
    keypoints -= keypoints[0].copy()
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
        left_calibration_path: str | Path | None = None,
        right_calibration_path: str | Path | None = None,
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
        self._calibration_paths = {
            side: Path(path).expanduser()
            for side, path in zip(SIDES, (left_calibration_path, right_calibration_path))
            if path is not None
        }
        self._max_frame_age_s = max_frame_age_s
        self._lock = threading.Lock()
        self._glove_sides: dict[int, str] = {}
        self._selected_ids: dict[str, int] = {}
        self._node_orders: dict[int, tuple[int, ...]] = {}
        self._frames: dict[int, tuple[float, np.ndarray]] = {}
        self._source_stamps: dict[int, int] = {}
        self._outputs: dict[int, tuple[float, np.ndarray | Exception]] = {}
        self._sessions = {}
        self._manus = None
        self._sdk = None
        self._initialized = False

    def connect(self) -> None:
        if self._initialized:
            return
        calibrations = {}
        for side, path in self._calibration_paths.items():
            data = path.read_bytes()
            if not data:
                raise ValueError(f"MANUS {side} calibration file is empty: {path}")
            calibrations[side] = data
        try:
            import manus_sdk
            import wuji_sdk
            from manus_sdk import (
                AxisPolarity, AxisView, ChainType, FingerJointType, HandMotion, SDKReturnCode, Side,
            )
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
        roles = _landmark_roles(ChainType, FingerJointType)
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
                    if calibrations:
                        self._apply_calibrations(calibrations)
                        calibrations.clear()
                    self._prepare_landmark_orders(roles)
                    self.read_targets()
                    return
                except TimeoutError as exc:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"MANUS startup did not receive both glove skeletons: {exc}") from exc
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

    def _apply_calibrations(self, calibrations: Mapping[str, bytes]) -> None:
        with self._lock:
            inventory = self._resolve_glove_ids()
        lib, ffi = self._manus.lib, self._manus.ffi
        codes = self._manus.SetGloveCalibrationReturnCode
        for side, data in calibrations.items():
            glove_id = inventory[side]
            path = self._calibration_paths[side]
            result = ffi.new("SetGloveCalibrationReturnCode*")
            payload = ffi.new("unsigned char[]", data)
            operation = f"load {side} glove {glove_id:#010x} calibration from {path}"
            self._check(lib.CoreSdk_SetGloveCalibration(glove_id, payload, len(data), result), operation)
            if result[0] != codes.Success:
                raise RuntimeError(f"MANUS failed to {operation} (calibration result {codes(result[0]).name})")
            logger.info("[MANUS] Applied %s glove %s calibration from %s", side, f"{glove_id:#010x}", path)
        with self._lock:
            self._selected_ids.update({side: inventory[side] for side in calibrations})

    def _on_landscape(self, landscape) -> None:
        devices = landscape.gloveDevices
        inventory = {
            int(glove.id): self._side_values[glove.side]
            for glove in (devices.gloves[i] for i in range(min(devices.gloveCount, 32)))
            if glove.side in self._side_values
        }
        with self._lock:
            self._glove_sides = inventory

    def _prepare_landmark_orders(self, roles: Sequence[tuple[int, int]]) -> None:
        lib, ffi = self._manus.lib, self._manus.ffi
        with self._lock:
            inventory = self._resolve_glove_ids()
        for side, glove_id in inventory.items():
            if glove_id in self._node_orders:
                continue
            count = ffi.new("uint32_t*")
            status = lib.CoreSdk_GetRawSkeletonNodeCount(glove_id, count)
            if status != self._success or not 21 <= count[0] <= 128:
                raise TimeoutError(f"MANUS {side} skeleton node inventory is unavailable")
            nodes = ffi.new("NodeInfo[]", count[0])
            if lib.CoreSdk_GetRawSkeletonNodeInfoArray(glove_id, nodes, count[0]) != self._success:
                raise TimeoutError(f"MANUS {side} skeleton hierarchy is unavailable")
            side_value = next(value for value, name in self._side_values.items() if name == side)
            order = _landmark_order(nodes, roles, side_value)
            with self._lock:
                self._node_orders[glove_id] = order

    def _on_skeleton(self, stream) -> None:
        lib, ffi = self._manus.lib, self._manus.ffi
        received = time.monotonic()
        with self._lock:
            orders = self._node_orders.copy()
        frames = {}
        for index in range(min(stream.skeletonsCount, 32)):
            info = ffi.new("RawSkeletonInfo*")
            if lib.CoreSdk_GetRawSkeletonInfo(index, info) != self._success:
                continue
            glove_id = int(info.gloveId)
            node_order = orders.get(glove_id)
            if node_order is None or not 21 <= info.nodesCount <= 128:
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
                points = manus_to_mediapipe(nodes, node_order)
            except ValueError:
                continue
            frames[glove_id] = received, points
        self._accept_skeleton_frames(frames, source_stamp=int(stream.publishTime.time))

    def _accept_skeleton_frames(
        self, frames: dict[int, tuple[float, np.ndarray]], *, source_stamp: int = 0,
    ) -> None:
        with self._lock:
            if not self._initialized:
                return
            for glove_id, frame in frames.items():
                if source_stamp and self._source_stamps.get(glove_id) == source_stamp:
                    continue
                previous = self._frames.get(glove_id)
                if previous is not None and previous[0] >= frame[0]:
                    continue
                self._frames[glove_id] = frame
                if source_stamp:
                    self._source_stamps[glove_id] = source_stamp
                side = self._glove_sides.get(glove_id)
                if side is not None:
                    # Advance the SDK's built-in filter at the glove's input cadence.
                    self._retarget_frame(side, glove_id, frame)

    def _retarget_frame(
        self, side: str, glove_id: int, frame: tuple[float, np.ndarray],
    ) -> np.ndarray | Exception:
        when, points = frame
        previous = self._outputs.get(glove_id)
        if previous is not None and previous[0] == when:
            return previous[1]
        try:
            target = checked_joint_positions(self._sessions[side].step(points)).copy()
        except Exception as exc:
            # Report retargeting failures to the control loop from its next read.
            target = exc
        self._outputs[glove_id] = when, target
        return target

    def _resolve_glove_ids(self) -> dict[str, int]:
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
                label = f" {expected:#010x}" if expected is not None else ""
                raise TimeoutError(f"MANUS {side} glove{label} is not connected")
            selected[side] = candidates[0]
        return selected

    def read_targets(self) -> dict[str, float]:
        if not self._initialized:
            raise RuntimeError("MANUS SDK is disconnected")
        with self._lock:
            now = time.monotonic()
            selected = {}
            for side, glove_id in self._resolve_glove_ids().items():
                if self._selected_ids.get(side, glove_id) != glove_id:
                    raise RuntimeError(f"MANUS {side} glove changed during the session")
                frame = self._frames.get(glove_id)
                if frame is None or now - frame[0] > self._max_frame_age_s:
                    raise TimeoutError(f"No fresh, complete MANUS {side} hand frame")
                self._selected_ids[side] = glove_id
                angles = self._retarget_frame(side, glove_id, frame)
                if isinstance(angles, Exception):
                    raise angles
                selected[side] = angles

        return {
            f"{side}_hand_{name}": float(value)
            for side, angles in selected.items()
            for name, value in zip(WUJI_JOINT_NAMES, angles)
        }

    get_action = read_targets

    def reset_motion_reference(self) -> None:
        with self._lock:
            for session in self._sessions.values():
                session.reset()
            self._outputs.clear()

    def disconnect(self) -> None:
        try:
            if self._initialized:
                self._check(self._manus.lib.CoreSdk_ShutDown(), "shut down Integrated SDK")
        finally:
            with self._lock:
                self._initialized = False
                self._sessions.clear()
                self._outputs.clear()
                self._selected_ids.clear()
                self._frames.clear()
                self._source_stamps.clear()
                self._node_orders.clear()
                self._glove_sides.clear()
            self._sdk = self._manus = None
