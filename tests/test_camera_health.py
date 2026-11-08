"""Camera faults must abort recording instead of silently reusing cached RGB."""

from types import SimpleNamespace
from unittest.mock import Mock
import threading
import time

import numpy as np
import pytest

from robots.camera_health import CameraFrameBuffer, CameraStreamError
from robots.dual_franka.franka_dual_arm import FrankaDualArm
from robots.dual_flexiv_rizon4s.flexiv_dual_arm import FlexivDualArm
from scripts.core import run_record as recording


IMAGE = np.zeros((2, 3, 3), dtype=np.uint8)


def test_read_failure_cannot_return_cached_frame_or_auto_recover():
    frames = CameraFrameBuffer(.03)
    frames.publish('right', IMAGE)
    frames.take(['right'])
    frames.fail('right', RuntimeError('RealSense USB disconnected'))
    frames.publish('right', IMAGE + 1)
    for operation in (lambda: frames.take(['right']), lambda: frames.check(['right'])):
        with pytest.raises(CameraStreamError, match='right.*USB disconnected'):
            operation()


def test_consumed_frame_is_not_reused_when_reader_stalls():
    frames = CameraFrameBuffer(.03)
    frames.publish('head', IMAGE)
    frames.take(['head'])
    start = time.monotonic()
    with pytest.raises(CameraStreamError, match='head.*frame'):
        frames.take(['head'])
    assert time.monotonic() - start < .3


def test_identical_pixels_from_new_reads_are_valid_and_receive_buffer_is_copied():
    frames = CameraFrameBuffer(.1)
    source = IMAGE.copy()
    for _ in range(3):
        frames.publish('head', source)
        image = frames.take(['head'])['head']
        np.testing.assert_array_equal(image, IMAGE)
        assert image is not source
    source[:] = 255
    np.testing.assert_array_equal(image, IMAGE)


def test_one_failed_camera_prevents_a_partial_three_camera_observation():
    frames = CameraFrameBuffer(.03)
    for name in ('head', 'left', 'right'):
        frames.publish(name, IMAGE)
    frames.take(('head', 'left', 'right'))
    frames.publish('head', IMAGE)
    frames.publish('left', IMAGE)
    with pytest.raises(CameraStreamError, match='right'):
        frames.take(('head', 'left', 'right'))


def test_new_read_wakes_waiting_consumer():
    frames = CameraFrameBuffer(.3)
    timer = threading.Timer(.01, frames.publish, args=('head', IMAGE))
    timer.start()
    try:
        assert frames.take(['head'])['head'].shape == IMAGE.shape
    finally:
        timer.join()


@pytest.mark.parametrize('adapter', [FrankaDualArm, FlexivDualArm])
def test_real_background_reader_latches_first_error(adapter):
    # Exercise production reader code, without constructing/connecting hardware.
    robot = object.__new__(adapter)
    robot.config = SimpleNamespace(camera_read_timeout_ms=1000)
    robot._camera_stop_event = threading.Event()
    robot._camera_frames = CameraFrameBuffer(.1)
    camera = Mock()
    camera.read.side_effect = [IMAGE, RuntimeError('USB disconnected')]
    robot._camera_read_loop('right', camera)
    assert camera.read.call_count == 2
    with pytest.raises(CameraStreamError, match='right.*USB disconnected'):
        robot._camera_frames.take(['right'])


def test_synchronous_camera_error_is_latched_for_nero_path():
    frames = CameraFrameBuffer(.1)
    camera = Mock()
    camera.read.side_effect = [IMAGE, RuntimeError('device disconnected'), IMAGE]
    frames.capture({'left': camera})
    with pytest.raises(CameraStreamError, match='left.*device disconnected'):
        frames.capture({'left': camera})
    with pytest.raises(CameraStreamError):
        frames.capture({'left': camera})
    assert camera.read.call_count == 2


def test_camera_error_at_save_boundary_prevents_persistence_and_discards_only_current():
    robot, dataset = Mock(), Mock()
    dataset.num_episodes = 2
    dataset.episode_buffer = {'size': 15}
    robot.check_camera_health.side_effect = CameraStreamError('right USB disconnected')
    with pytest.raises(CameraStreamError):
        recording._save_camera_checked_episode(robot, dataset)
    dataset.save_episode.assert_not_called()
    recording._discard_camera_failed_episode(dataset)
    dataset.clear_episode_buffer.assert_called_once_with()
    assert dataset.num_episodes == 2
