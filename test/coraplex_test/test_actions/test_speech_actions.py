"""
Tests of the actions in which the robot talks to the people around it.
"""

from __future__ import annotations

import logging
import threading

import pytest
from rosidl_runtime_py.utilities import get_message
from typing_extensions import Any

from coraplex.robot_plans.actions.core.speech import RobotVoiceInput, SayAction
from ...plan_running import run_plan

# %% saying a sentence


@pytest.mark.skipif(
    not RobotVoiceInput.is_message_installed(),
    reason="The robot's ROS workspace is not sourced",
)
def test_the_robot_says_the_sentence_in_english(simple_pr2_context, rclpy_node) -> None:
    _, _, extensions = simple_pr2_context
    sentence = "I will drive to the dining table."
    voice_message_type = get_message(RobotVoiceInput.MESSAGE)
    heard_messages: list[Any] = []
    message_arrived = threading.Event()

    def hear(message: Any) -> None:
        heard_messages.append(message)
        message_arrived.set()

    rclpy_node.create_subscription(voice_message_type, RobotVoiceInput.TOPIC, hear, 10)

    run_plan(SayAction(sentence=sentence), extensions, ros_node=rclpy_node)

    assert message_arrived.wait(timeout=5.0)
    [message] = heard_messages
    assert message.sentence == sentence
    assert message.language == voice_message_type.ENGLISH


@pytest.mark.skipif(
    RobotVoiceInput.is_message_installed(),
    reason="The robot's ROS workspace gives it a voice",
)
def test_a_robot_without_a_voice_logs_the_sentence(
    simple_pr2_context, rclpy_node, caplog
) -> None:
    _, _, extensions = simple_pr2_context
    sentence = "I will drive to the dining table."

    with caplog.at_level(logging.WARNING):
        run_plan(SayAction(sentence=sentence), extensions, ros_node=rclpy_node)

    assert any(sentence in record.getMessage() for record in caplog.records)
