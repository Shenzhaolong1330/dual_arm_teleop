"""Exercise Nero camera readers and connection isolation without camera hardware."""

from pathlib import Path
import queue
import tempfile
import threading
import unittest
from unittest.mock import Mock

import numpy as np

from robots.camera_health import CameraFrameBuffer, CameraStreamError
from robots.dual_agilex_nero.config_nero import NeroDualArmConfig
from robots.dual_agilex_nero.nero_dual_arm import NeroDualArm


IMAGE = np.zeros((2, 3, 3), dtype=np.uint8)


class QueueCamera:
    def __init__(self):
        self.items = queue.Queue()
        self.entered = threading.Event()
        self.read_threads = set()
        self.disconnect_count = 0
        self.is_connected = False

    def connect(self):
        self.is_connected = True

    def read(self):
        self.read_threads.add(threading.get_ident())
        self.entered.set()
        item = self.items.get(timeout=2)
        if isinstance(item, Exception):
            raise item
        return item

    def disconnect(self):
        self.disconnect_count += 1
        self.is_connected = False
        self.items.put(RuntimeError("camera closed"))


class NeroCameraThreadsTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.robot = NeroDualArm(NeroDualArmConfig(
            cameras={}, use_gripper=False, calibration_dir=Path(self.temp.name),
        ))
        self.addCleanup(self.robot._stop_cameras)

    def cameras(self):
        self.robot.cameras = {name: QueueCamera() for name in ("head", "left", "right")}
        return self.robot.cameras

    def test_three_cameras_read_independently_and_each_observation_needs_new_frames(self):
        cameras = self.cameras()
        self.robot._connect_cameras()
        # Every reader must enter its blocking read before ANY camera supplies
        # a frame. A sequential reader would block at the first camera here.
        for camera in cameras.values():
            self.assertTrue(camera.entered.wait(timeout=1))
        self.assertEqual(len({next(iter(cam.read_threads)) for cam in cameras.values()}), 3)
        for number in (1, 2):
            for index, camera in enumerate(cameras.values()):
                camera.items.put(IMAGE + index + number)
            frames = self.robot._snapshot_camera_frames()
            self.assertEqual(set(frames), set(cameras))
            for index, name in enumerate(cameras):
                np.testing.assert_array_equal(frames[name], IMAGE + index + number)
        self.robot.check_camera_health()
        self.assertAlmostEqual(self.robot._camera_frames.timeout_sec, 0.5)

    def test_first_read_error_latches_and_old_frames_cannot_be_returned(self):
        cameras = self.cameras()
        self.robot._connect_cameras()
        for camera in cameras.values():
            camera.items.put(IMAGE)
        self.robot._snapshot_camera_frames()
        cameras["right"].items.put(RuntimeError("USB disconnected"))
        self.robot._camera_threads["right"].join(timeout=1)
        self.assertFalse(self.robot._camera_threads["right"].is_alive())
        cameras["right"].items.put(IMAGE + 1)
        for operation in (self.robot._snapshot_camera_frames, self.robot.check_camera_health):
            with self.assertRaisesRegex(CameraStreamError, "right.*USB disconnected"):
                operation()

    def test_reader_stall_does_not_reuse_the_previous_frame(self):
        self.robot.config.camera_frame_timeout_sec = 0.04
        self.cameras()
        self.robot._connect_cameras()
        for camera in self.robot.cameras.values():
            camera.items.put(IMAGE)
        self.robot._snapshot_camera_frames()
        with self.assertRaisesRegex(CameraStreamError, "frame"):
            self.robot._snapshot_camera_frames()

    def test_disconnect_stops_readers_closes_buffer_and_releases_rpc(self):
        cameras = self.cameras()
        self.robot._robot = Mock()
        rpc = self.robot._robot
        self.robot._supports_servo_gate = True
        self.robot.is_connected = True
        self.robot._connect_cameras()
        threads = list(self.robot._camera_threads.values())
        for camera in cameras.values():
            self.assertTrue(camera.entered.wait(timeout=1))
        self.robot.disconnect()
        self.assertTrue(all(not thread.is_alive() for thread in threads))
        self.assertTrue(all(camera.disconnect_count == 1 for camera in cameras.values()))
        self.assertEqual(self.robot._camera_threads, {})
        self.assertEqual(self.robot._connected_cameras, {})
        self.assertFalse(self.robot.is_connected)
        self.assertIsNone(self.robot._robot)
        self.assertEqual(
            [call.args for call in rpc.set_cartesian_servo_enabled.call_args_list],
            [("left_robot", False), ("right_robot", False)],
        )
        rpc.close.assert_called_once_with()
        with self.assertRaisesRegex(CameraStreamError, "closed"):
            self.robot._camera_frames.take(cameras)

    def test_old_session_late_frame_or_error_does_not_touch_new_session(self):
        for late_result in (IMAGE + 99, RuntimeError("old USB failure")):
            with self.subTest(late_result=type(late_result).__name__):
                old_stop, old_frames = threading.Event(), CameraFrameBuffer(0.5)
                old_camera = QueueCamera()
                old_thread = threading.Thread(
                    target=self.robot._camera_read_loop,
                    args=("head", old_camera, old_stop, old_frames),
                    daemon=True,
                )
                old_thread.start()
                self.assertTrue(old_camera.entered.wait(timeout=1))
                old_stop.set()
                old_frames.close()
                cameras = self.cameras()
                self.robot._connect_cameras()
                for camera in cameras.values():
                    camera.items.put(IMAGE + 7)
                old_camera.items.put(late_result)
                old_thread.join(timeout=1)
                self.assertFalse(old_thread.is_alive())
                frames = self.robot._snapshot_camera_frames()
                for frame in frames.values():
                    np.testing.assert_array_equal(frame, IMAGE + 7)
                self.robot.check_camera_health()
                self.robot._stop_cameras()

    def test_partial_camera_connection_failure_closes_already_opened_cameras(self):
        cameras = self.cameras()
        cameras["left"].connect = Mock(side_effect=RuntimeError("connect failed"))
        with self.assertRaisesRegex(RuntimeError, "connect failed"):
            self.robot._connect_cameras()
        self.assertEqual(cameras["head"].disconnect_count, 1)
        self.assertEqual(cameras["left"].disconnect_count, 1)
        self.assertEqual(cameras["right"].disconnect_count, 0)
        self.assertEqual(self.robot._camera_threads, {})
        self.assertEqual(self.robot._connected_cameras, {})
