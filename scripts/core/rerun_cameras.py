"""Live RGB views for the station's RealSense cameras."""

from collections.abc import Iterable

import numpy as np
import rerun as rr
import rerun.blueprint as rrb

from lerobot.utils.visualization_utils import log_rerun_data


_CAMERA_VIEWS = {
    "left_wrist_image": "Left wrist",
    "head_image": "Head",
    "right_wrist_image": "Right wrist",
}


def init_camera_blueprint(camera_names: Iterable[str], *, show_signals: bool = False) -> None:
    names = set(camera_names)
    views = [
        rrb.Spatial2DView(name=label, origin=f"/observation.{key}")
        for key, label in _CAMERA_VIEWS.items() if key in names
    ]
    if views:
        layout = rrb.Horizontal(*views, name="Cameras")
        if show_signals:
            layout = rrb.Tabs(layout, rrb.TimeSeriesView(name="Robot signals"), active_tab=0)
        rr.send_blueprint(rrb.Blueprint(layout))


def log_camera_observations(observation: dict) -> None:
    for key in _CAMERA_VIEWS:
        if key in observation:
            image = observation[key]
            if image.ndim == 3 and image.shape[0] in (1, 3, 4) and image.shape[-1] not in (1, 3, 4):
                image = np.moveaxis(image, 0, -1)
            rr.log(f"observation.{key}", rr.Image(image))


def log_recording_preview(observation: dict, action: dict | None = None) -> None:
    log_camera_observations(observation)
    signals = {key: value for key, value in observation.items() if key not in _CAMERA_VIEWS}
    log_rerun_data(observation=signals, action=action)
