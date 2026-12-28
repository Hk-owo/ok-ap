"""Restart the previous run when the same Windows schedule fires again."""

from functools import update_wrapper

_PATCH_INSTALLED = False


def install_schedule_policy_patch():
    global _PATCH_INSTALLED
    if _PATCH_INSTALLED:
        return

    from ok.util.windows_schedule import WindowsScheduleManager

    generate = WindowsScheduleManager._generate_task_xml

    def generate_task_xml(self: WindowsScheduleManager, *args, **kwargs) -> str:
        xml = generate(self, *args, **kwargs)
        # Both COM and schtasks register this XML. Preserve its UTF-16 declaration and namespace.
        return xml.replace(
            "<MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>",
            "<MultipleInstancesPolicy>StopExisting</MultipleInstancesPolicy>",
            1,
        )

    update_wrapper(generate_task_xml, generate)
    WindowsScheduleManager._generate_task_xml = generate_task_xml
    _PATCH_INSTALLED = True
