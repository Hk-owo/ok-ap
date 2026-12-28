import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from xml.etree import ElementTree

from ok.util.windows_schedule import TriggerType, WindowsScheduleManager

from src.patches import schedule_policy_patch


class TestSchedulePolicyPatch(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(schedule_policy_patch, "_PATCH_INSTALLED", False))
        self.enterContext(
            patch.object(WindowsScheduleManager, "_generate_task_xml", WindowsScheduleManager._generate_task_xml)
        )
        schedule_policy_patch.install_schedule_policy_patch()
        self.manager = WindowsScheduleManager.__new__(WindowsScheduleManager)
        self.manager.SCHEDULE_ROOT_PATH = r"\ok-ap"

    def assert_schedule(self, xml, arguments):
        root = ElementTree.fromstring(xml)
        self.assertEqual(root.findtext("{*}Settings/{*}MultipleInstancesPolicy"), "StopExisting")
        self.assertEqual(root.findtext("{*}Actions/{*}Exec/{*}Arguments"), arguments)
        self.assertEqual(root.findtext("{*}Settings/{*}ExecutionTimeLimit"), "PT2H")

    def test_daily_via_com(self):
        installed = WindowsScheduleManager._generate_task_xml
        schedule_policy_patch.install_schedule_policy_patch()
        self.assertIs(WindowsScheduleManager._generate_task_xml, installed)

        service = self.manager.SCHEDULE_SERVICE = Mock()
        target = "src.tasks.onetime.daily_task.DailyTask"
        with (
            patch.object(self.manager, "is_com_available", return_value=True),
            patch.object(self.manager, "_create_task_via_schtasks", return_value=False),
        ):
            self.assertTrue(
                self.manager._create_task_via_com(
                    "daily", 1, TriggerType.DAILY, 2, 8, 0, True, True, "", r"\ok-ap\daily", task_identifier=target
                )
            )
        definition = service.GetFolder.return_value.RegisterTaskDefinition.call_args.args[1]
        self.assert_schedule(definition.XmlText, f"main.py -t {target} -e")

    def test_super_queue_via_schtasks(self):
        target = "cloud.window_route.SuperQueueTask"

        def read_xml(command, **kwargs):
            xml = Path(command[command.index("/XML") + 1]).read_text(encoding="utf-16")
            self.assert_schedule(xml, f"main.py -t {target}")
            return Mock(returncode=0)

        with patch("ok.util.windows_schedule.subprocess.run", side_effect=read_xml) as run:
            self.assertTrue(
                self.manager._create_task_via_schtasks(
                    "queue", 8, TriggerType.DAILY, True, r"\ok-ap\queue", 2, 8, 0, False, task_identifier=target
                )
            )
            run.assert_called_once()
