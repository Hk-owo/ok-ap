import unittest
from unittest.mock import Mock, call

from ok import TaskDisabledException, WaitFailedException

from src.core.base_game_task import BaseGameTask
from src.data.page import PageNotFoundError, page_main


class TestMainRecovery(unittest.TestCase):
    def advance_time(self, timeout):
        self.now += timeout

    def navigation_task(self):
        task = object.__new__(BaseGameTask)
        task._logged_in = False
        task.check_resolution = Mock()
        task.info_set = Mock()
        task.tr = lambda message: message
        self.now = 0.0
        task.active_time = lambda: self.now
        task.sleep = self.advance_time
        task.next_frame = object
        task.is_loading_screen = lambda frame=None: self.now < 40
        task.ui_page_appear = lambda page: page is page_main
        return task

    def test_login_can_load_for_more_than_thirty_seconds(self):
        task = self.navigation_task()
        task.ensure_main()
        self.assertTrue(task._logged_in)
        self.assertGreaterEqual(self.now, 40)

    def test_shorter_caller_timeout_still_applies_during_loading(self):
        task = self.navigation_task()
        with self.assertRaises(WaitFailedException):
            task.ensure_main(time_out=5)
        self.assertLess(self.now, 5.2)
        self.assertFalse(task._logged_in)

    def test_popup_retry_uses_remaining_active_time(self):
        task = self.navigation_task()
        task.ui_ensure = Mock(side_effect=[PageNotFoundError(), True])
        task.handle_login = Mock(return_value=True)
        task.ensure_main(time_out=600)
        self.assertEqual(task.ui_ensure.call_args_list, [
            call(page_main, time_out=600),
            call(page_main, time_out=600 - task.once_sleep_time),
        ])

    def test_cancelled_navigation_does_not_mark_logged_in(self):
        task = self.navigation_task()
        task.ui_ensure = Mock(return_value=False)
        with self.assertRaises(TaskDisabledException):
            task.ensure_main()
        self.assertFalse(task._logged_in)

    def test_stops_after_first_handled_popup(self):
        task = object.__new__(BaseGameTask)
        task.ui_ensure = Mock(side_effect=PageNotFoundError())
        task.handle_login = Mock(return_value=False)
        task.handle_confirm = Mock(return_value=True)
        task.handle_claim_popup = Mock()
        task.sleep = Mock()
        task.back = Mock()
        self.assertFalse(task._ensure_main(True))
        task.handle_claim_popup.assert_not_called()
        task.back.assert_not_called()

    def test_unknown_page_uses_back_when_nothing_handled(self):
        task = object.__new__(BaseGameTask)
        task.ui_ensure = Mock(side_effect=PageNotFoundError())
        task.handle_login = Mock(return_value=False)
        task.handle_confirm = Mock(return_value=False)
        task.handle_claim_popup = Mock(return_value=False)
        task.sleep = Mock()
        task.back = Mock()
        self.assertFalse(task._ensure_main(True))
        task.back.assert_called_once_with()
