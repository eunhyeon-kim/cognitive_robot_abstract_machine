"""
Tests of the actions in which the robot talks to the people around it.
"""

from __future__ import annotations

import threading

from std_msgs.msg import String

from coraplex.robot_plans.actions.core.speech import RobotVoiceTopic, SayAction
from ...plan_running import run_plan

# %% saying a sentence


def test_the_robot_hands_the_sentence_to_its_voice(
    simple_pr2_context, rclpy_node
) -> None:
    _, _, extensions = simple_pr2_context
    sentence = "I will drive to the dining table."
    heard_messages: list[String] = []
    message_arrived = threading.Event()

    def hear(message: String) -> None:
        heard_messages.append(message)
        message_arrived.set()

    rclpy_node.create_subscription(
        String, RobotVoiceTopic.SENTENCE_TO_SAY, hear, 10
    )

    run_plan(SayAction(sentence=sentence), extensions, ros_node=rclpy_node)

    assert message_arrived.wait(timeout=5.0)
    [message] = heard_messages
    assert message.data == sentence
