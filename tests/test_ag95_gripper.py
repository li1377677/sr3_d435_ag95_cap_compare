import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import config
from ag95_gripper import AG95Gripper


class Values(list):
    def content(self):
        return self


class GripperReadRetryTests(unittest.TestCase):
    def make_gripper(self, transaction):
        robot = Mock()
        robot.setxPanelRS485.side_effect = lambda _power, _enabled, ec: ec.update(ec=0)
        robot.XPRWModbusRTUReg.side_effect = transaction
        sdk = SimpleNamespace(
            xPanelOptVout=SimpleNamespace(supply24v=1),
            PyTypeVectorInt=lambda values: Values(values),
        )
        gripper = AG95Gripper(SimpleNamespace(robot=robot, sdk=sdk))
        return gripper, robot

    def test_transient_register_read_error_is_retried(self):
        calls = 0

        def transaction(_slave, _function, _address, _dtype, _count, values, _flag, ec):
            nonlocal calls
            calls += 1
            if calls < 3:
                ec.update(ec=-1, message="temporary")
                return
            values[:] = [1, 2, 3]
            ec.update(ec=0)

        gripper, robot = self.make_gripper(transaction)
        with patch("ag95_gripper.time.sleep"):
            self.assertEqual(gripper.read_registers(0x0200, 3), [1, 2, 3])
        self.assertEqual(robot.XPRWModbusRTUReg.call_count, 3)

    def test_persistent_register_read_error_stops_after_configured_retries(self):
        def transaction(*args):
            args[-1].update(ec=-1, message="disconnected")

        gripper, robot = self.make_gripper(transaction)
        with patch("ag95_gripper.time.sleep"):
            with self.assertRaisesRegex(RuntimeError, "0x0200.*disconnected"):
                gripper.read_registers(0x0200, 3)
        self.assertEqual(robot.XPRWModbusRTUReg.call_count, config.GRIPPER_READ_RETRIES)

    def test_out_of_range_register_values_are_rejected_and_reread(self):
        gripper, _ = self.make_gripper(lambda *_args: None)
        gripper.read_registers = Mock(side_effect=[(3, 1, 32822)] * config.GRIPPER_STATE_VALIDATION_RETRIES)
        with patch("ag95_gripper.time.sleep"):
            with self.assertRaisesRegex(RuntimeError, "越界值"):
                gripper.read_state()
        self.assertEqual(gripper.read_registers.call_count, config.GRIPPER_STATE_VALIDATION_RETRIES)

    def test_valid_register_state_is_returned(self):
        gripper, _ = self.make_gripper(lambda *_args: None)
        gripper.read_registers = Mock(side_effect=[[1, 2, 328], [1]])
        self.assertEqual(gripper.read_state()["position_per_mille"], 328)


if __name__ == "__main__":
    unittest.main()
