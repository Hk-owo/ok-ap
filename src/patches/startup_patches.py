from __future__ import annotations

_PATCH_INSTALLED = False


def install_early_startup_patches() -> None:
    """加载配置时安装，须早于 OK 筛选捕获后端和 Qt 加载翻译。"""
    from src.patches.language_patch import install_language_patch
    from src.patches.window_capture_patch import install_window_capture_patch

    install_language_patch()
    install_window_capture_patch()


def install_startup_patches():
    """由框架的 my_app 钩子安装其余补丁。"""
    global _PATCH_INSTALLED
    if _PATCH_INSTALLED:
        return

    from src.core.i18n import ensure_mo_compiled
    from src.patches.child_session_patch import install_child_session_patch
    from src.patches.key_mapping_settings_patch import install_key_mapping_settings_patch
    from src.patches.manual_screenshot_patch import install_manual_screenshot_patch
    from src.patches.no_frame_task_patch import install_no_frame_task_patch
    from src.patches.ocr_text_fix_patch import install_ocr_text_fix_patch
    from src.patches.overlay_blur_persist_patch import install_overlay_blur_persist_patch
    from src.patches.schedule_policy_patch import install_schedule_policy_patch
    from src.patches.screenshot_sidecar_patch import install_screenshot_sidecar_patch
    from src.patches.start_login_page_patch import install_start_login_page_patch
    from src.patches.task_config_lock_patch import install_task_config_lock_patch
    from src.patches.task_login_patch import install_task_login_patch
    from src.patches.trigger_suspension_patch import install_trigger_suspension_patch

    ensure_mo_compiled()
    install_child_session_patch()
    install_key_mapping_settings_patch()
    install_manual_screenshot_patch()
    install_no_frame_task_patch()
    install_ocr_text_fix_patch()
    install_overlay_blur_persist_patch()
    install_schedule_policy_patch()
    install_screenshot_sidecar_patch()
    install_start_login_page_patch()
    install_task_config_lock_patch()
    install_task_login_patch()
    install_trigger_suspension_patch()
    _PATCH_INSTALLED = True
