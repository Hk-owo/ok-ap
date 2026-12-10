"""Load inference settings and select the OCR backend in ok-script 3.0.23."""

from collections.abc import Callable
from functools import partial, wraps
from pathlib import Path
from typing import Protocol, cast

from ok import Logger
from ok.util.config import Config

from src.core.inference import (
    INFERENCE_BACKEND,
    INFERENCE_CONFIG_KEY_MIGRATIONS,
    INFERENCE_OPTIONS,
    WindowsMLBackend,
    windows_ml_backend,
)

logger = Logger.get_logger(__name__)
_PATCH_INSTALLED = False


class _PatchableTaskExecutor(Protocol):
    _create_ocr_lib: Callable[..., object]


class _PatchableConfig(Protocol):
    verify_config: Callable[..., bool]


def _create_openvino_cpu_ocr():
    from onnxocr.onnx_paddleocr import ONNXPaddleOcr

    return ONNXPaddleOcr(logger=logger, use_angle_cls=False, use_openvino=True, use_npu=False)


def install_inference_patch():
    global _PATCH_INSTALLED
    if _PATCH_INSTALLED:
        return

    from ok.task.TaskExecutor import TaskExecutor

    verify_config = Config.verify_config
    create_ocr = TaskExecutor._create_ocr_lib

    @wraps(verify_config)
    def verify_inference_config(self, current, default_config):
        if (
            INFERENCE_BACKEND in default_config
            and isinstance(current, dict)
            and Path(self.config_file).name == f"{INFERENCE_OPTIONS.name}.json"
        ):
            # Migrate before ok-script drops keys absent from the new defaults.
            for old_key, new_key in INFERENCE_CONFIG_KEY_MIGRATIONS.items():
                if old_key in current:
                    current.setdefault(new_key, current[old_key])
            preference = current.get(INFERENCE_BACKEND)
            if not isinstance(preference, str) or preference not in WindowsMLBackend:
                current.pop(INFERENCE_BACKEND, None)
        return verify_config(self, current, default_config)

    @wraps(create_ocr)
    def create_ocr_lib(self, name):
        ocr_config = (self.config.get("ocr") or {}).get(name, {})
        if name != "default" or ocr_config.get("lib") != "onnxocr":
            return create_ocr(self, name)
        backend = windows_ml_backend(self.global_config)
        if backend is None:
            return create_ocr(self, name)

        fallback = _create_openvino_cpu_ocr if backend is WindowsMLBackend.CPU else partial(create_ocr, self, name)
        try:
            from src.core.ocr_inference import WindowsMLOcr

            return WindowsMLOcr(fallback, backend=backend)
        except Exception as exc:
            logger.warning(f"Windows ML OCR unavailable, using the configured OCR backend: {exc}")
        return fallback()

    cast(_PatchableConfig, Config).verify_config = verify_inference_config
    cast(_PatchableTaskExecutor, TaskExecutor)._create_ocr_lib = create_ocr_lib
    _PATCH_INSTALLED = True
