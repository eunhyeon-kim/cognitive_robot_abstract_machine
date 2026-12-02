"""
Actions in which the robot talks to the people around it.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import StrEnum
from importlib.util import find_spec

from rosidl_runtime_py.utilities import get_message

import krrood.symbolic_math.symbolic_math as sm
from coraplex.robot_plans.actions.base import GoalAction
from cramph.node import EndedByOwner, NodeArtifacts, StatechartNode
from giskardpy.motion_statechart.ros2_nodes.topics import PublishOnStart

logger = logging.getLogger(__name__)

# %% the robot's voice


class RobotVoiceInput(StrEnum):
    """
    The input of the HSR's speech engine.
    """

    TOPIC = "/talk_request"
    """
    Topic the speech engine reads the sentences to say from.
    """

    MESSAGE = "tmc_voice_msgs/msg/Voice"
    """
    Message type of the sentences, provided by the robot's ROS workspace.
    """

    @classmethod
    def is_message_installed(cls) -> bool:
        """
        :return: Whether the robot's ROS workspace providing :attr:`MESSAGE` is sourced.
        """
        return find_spec(cls.MESSAGE.split("/")[0]) is not None


# %% a sentence without a voice


@dataclass(eq=False, repr=False, kw_only=True)
class LogUnvoicedSentence(EndedByOwner, StatechartNode):
    """
    Logs, as a warning, a sentence the robot cannot say because it has no voice, and
    observes True right away.
    """

    sentence: str
    """
    The sentence the robot would have said.
    """

    def build_artifacts(self) -> NodeArtifacts:
        return NodeArtifacts(observation=sm.Scalar.const_true())

    def on_start(self) -> None:
        super().on_start()
        logger.warning(
            f"Not said, since {RobotVoiceInput.MESSAGE} is missing: {self.sentence}"
        )


# %% saying a sentence


@dataclass(eq=False, repr=False, kw_only=True)
class SayAction(GoalAction):
    """
    Hands a sentence to the HSR's speech engine, which says it in English.

    Without the robot's ROS workspace, as in simulation, the sentence is only logged.
    The action succeeds once the sentence is handed over, so the robot speaks while the
    next action already runs.
    """

    sentence: str
    """
    What the robot says, in English.
    """

    def create_goal(self) -> StatechartNode:
        if not RobotVoiceInput.is_message_installed():
            return LogUnvoicedSentence(sentence=self.sentence)
        voice_message_type = get_message(RobotVoiceInput.MESSAGE)
        return PublishOnStart(
            topic_name=RobotVoiceInput.TOPIC,
            msg=voice_message_type(
                language=voice_message_type.ENGLISH, sentence=self.sentence
            ),
        )
