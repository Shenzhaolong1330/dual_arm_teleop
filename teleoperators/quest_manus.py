"""Use Quest for arm increments and MANUS for absolute finger targets."""

import logging

from teleoperators.oculus_teleoperator import OculusTeleop


logger = logging.getLogger(__name__)


class QuestManusTeleop(OculusTeleop):
    """Keep Quest episode controls and add same-side MANUS finger commands."""

    def __init__(self, quest_config, manus_config):
        super().__init__(quest_config)
        from teleoperators.manus_input import ManusRetargeter

        self._manus = ManusRetargeter(**manus_config)

    def connect(self):
        logger.info("[STARTUP] Waiting for both MANUS glove skeletons")
        self._manus.connect()
        try:
            logger.info("[STARTUP] Both MANUS glove streams ready. Connecting Quest")
            super().connect()
        except BaseException:
            self._manus.disconnect()
            raise

    def get_action(self):
        action = super().get_action()
        if any(action.get(key) for key in (
            "save_episode_requested", "discard_episode_requested", "reset_requested",
        )):
            return action
        return {**action, **self._manus.get_action()}

    def disconnect(self):
        try:
            super().disconnect()
        finally:
            self._manus.disconnect()
