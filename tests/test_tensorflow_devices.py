"""Device policy prevents server preallocation and supports reused workers."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fl_defense.utils import tensorflow_devices as devices


class TensorFlowDeviceTests(unittest.TestCase):
    def test_server_hides_all_visible_gpus(self):
        with patch.object(devices.tf, "config") as config:
            config.get_visible_devices.return_value = [object(), object()]
            devices.configure_server_devices()
            config.set_visible_devices.assert_called_once_with([], "GPU")
            config.experimental.set_memory_growth.assert_not_called()

    def test_cpu_only_process_needs_no_device_changes(self):
        with patch.object(devices.tf, "config") as config:
            config.get_visible_devices.return_value = []
            devices.configure_server_devices()
            devices.configure_client_devices()
            config.set_visible_devices.assert_not_called()
            config.experimental.set_memory_growth.assert_not_called()

    def test_client_configures_each_gpu_and_skips_already_enabled_growth(self):
        gpus = [SimpleNamespace(name="GPU:0"), SimpleNamespace(name="GPU:1")]
        with patch.object(devices.tf, "config") as config:
            config.get_visible_devices.return_value = gpus
            config.experimental.get_memory_growth.side_effect = [None, False, True, True]
            devices.configure_client_devices()
            devices.configure_client_devices()
            self.assertEqual(config.experimental.set_memory_growth.call_count, 2)
            self.assertEqual(config.experimental.set_memory_growth.call_args_list[0].args,
                             (gpus[0], True))
            self.assertEqual(config.experimental.set_memory_growth.call_args_list[1].args,
                             (gpus[1], True))
            config.set_visible_devices.assert_not_called()

    def test_late_configuration_fails_with_restart_instruction(self):
        for configure, operation in ((devices.configure_server_devices, "server"),
                                     (devices.configure_client_devices, "client")):
            with self.subTest(operation=operation), patch.object(devices.tf, "config") as config:
                config.get_visible_devices.return_value = [SimpleNamespace(name="GPU:0")]
                config.experimental.get_memory_growth.return_value = False
                error = RuntimeError("already initialized")
                config.set_visible_devices.side_effect = error
                config.experimental.set_memory_growth.side_effect = error
                with self.assertRaisesRegex(RuntimeError, "Start a fresh Flower") as raised:
                    configure()
                self.assertIs(raised.exception.__cause__, error)


if __name__ == "__main__":
    unittest.main()
