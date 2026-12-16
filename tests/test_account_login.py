import unittest
from unittest.mock import Mock, call

from src.account.login import login_account
from src.data.feature_list import FeatureList


class TestAccountLogin(unittest.TestCase):
    def test_logout_then_verify_the_same_account_before_login(self):
        task = Mock()
        task.find_one.side_effect = [None, "logout"]
        task.wait_feature.side_effect = ["switch", "login"]
        task.wait_ocr.side_effect = [["row"], ["selected"]]

        self.assertTrue(login_account(task, "13800001111"))

        task.active_and_send_mouse_delta.assert_called_once_with(0, 0, activate=True, only_activate=True)
        self.assertEqual(task.wait_click_feature.call_args.kwargs["feature"], FeatureList.confirm_button_2)
        self.assertEqual(task.click_at_box.call_args_list, [call("logout"), call("switch"), call("row"), call("login")])
        row, selected = task.wait_ocr.call_args_list
        self.assertIs(row.kwargs["match"], selected.kwargs["match"])
        self.assertRegex("138＊＊＊＊1111", row.kwargs["match"])
        self.assertNotRegex("138****2222", selected.kwargs["match"])

    def test_no_click_when_logout_cannot_get_focus(self):
        task = Mock()
        task.find_one.side_effect = [None, "logout"]
        task.active_and_send_mouse_delta.return_value = False

        self.assertFalse(login_account(task, "first"))
        task.click_at_box.assert_not_called()
        task.wait_ocr.assert_not_called()

    def test_ambiguous_selection_stops_before_login(self):
        task = Mock()
        task.find_one.side_effect = ["login", "switch"]
        task.wait_feature.return_value = "login"
        task.wait_ocr.side_effect = [["row"], ["first", "second"]]

        self.assertFalse(login_account(task, "first"))
        self.assertEqual(task.click_at_box.call_args_list, [call("switch"), call("row")])
