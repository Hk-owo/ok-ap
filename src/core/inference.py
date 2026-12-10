from __future__ import annotations

import sys
from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from threading import Lock, Thread
from typing import TYPE_CHECKING

from ok import ConfigOption, Logger

if TYPE_CHECKING:
    from ok.util.GlobalConfig import GlobalConfig
    from onnxruntime import InferenceSession, OrtEpDevice
    from windowsml import EpCatalog

logger = Logger.get_logger(__name__)

WINDOWS_ML_ACCELERATION = "使用 Windows ML 加速"
INFERENCE_BACKEND = "推理后端"
INFERENCE_CONFIG_KEY_MIGRATIONS = {"使用 GPU 加速": WINDOWS_ML_ACCELERATION}


class WindowsMLBackend(StrEnum):
    AUTO = "自动选择"
    NVIDIA = "NVIDIA TensorRT RTX"
    AMD = "AMD GPU"
    INTEL = "Intel OpenVINO GPU"
    INTEL_NPU = "Intel OpenVINO NPU"
    AMD_NPU = "AMD Vitis AI NPU"
    DIRECTML = "DirectML"
    CPU = "ONNX Runtime CPU"


INFERENCE_OPTIONS = ConfigOption(
    "推理设置",
    {WINDOWS_ML_ACCELERATION: True, INFERENCE_BACKEND: WindowsMLBackend.AUTO.value},
    config_description={
        WINDOWS_ML_ACCELERATION: (
            "使用 Windows ML 推理 YOLO 和 OCR。支持的系统可能在后台下载 GPU 或 NPU 推理组件。修改推理设置后重启应用生效。"
        ),
        INFERENCE_BACKEND: "选择优先使用的后端。所选后端不可用时自动回退。",
    },
    config_type={
        WINDOWS_ML_ACCELERATION: {"sub_configs": {True: [INFERENCE_BACKEND]}},
        INFERENCE_BACKEND: {"type": "drop_down", "options": [backend.value for backend in WindowsMLBackend]},
    },
)

_DIRECTML = "DmlExecutionProvider"
_CPU = "CPUExecutionProvider"
_AMD_GPU = "amdgpuexecutionprovider"
_OPENVINO = "openvinoexecutionprovider"
_NVIDIA_GPU = "nvtensorrtrtxexecutionprovider"
_MIGRAPHX = "migraphxexecutionprovider"
_VITIS_AI = "vitisaiexecutionprovider"
_GPU_PROVIDERS = {
    WindowsMLBackend.AUTO: frozenset({_AMD_GPU, _OPENVINO, _NVIDIA_GPU, _MIGRAPHX}),
    WindowsMLBackend.NVIDIA: frozenset({_NVIDIA_GPU}),
    WindowsMLBackend.AMD: frozenset({_AMD_GPU, _MIGRAPHX}),
    WindowsMLBackend.INTEL: frozenset({_OPENVINO}),
}
_NPU_PROVIDERS = {
    WindowsMLBackend.AUTO: frozenset({_OPENVINO, _VITIS_AI}),
    WindowsMLBackend.INTEL_NPU: frozenset({_OPENVINO}),
    WindowsMLBackend.AMD_NPU: frozenset({_VITIS_AI}),
}
_EP_CATALOG_MIN_BUILD = 26100


class WindowsMLInferenceError(RuntimeError):
    """Windows ML could not run a model on any of its available backends."""


@lru_cache(maxsize=1)
def windows_ml_backend(config: GlobalConfig | None) -> WindowsMLBackend | None:
    """Snapshot the preference shared by OCR and YOLO. None selects the original backend."""
    if config is None:
        return None
    try:
        inference_config = config.get_config(INFERENCE_OPTIONS.name)
    except RuntimeError:
        return None
    if inference_config.get(WINDOWS_ML_ACCELERATION) is not True:
        return None
    try:
        return WindowsMLBackend(inference_config.get(INFERENCE_BACKEND))
    except ValueError:
        return WindowsMLBackend.AUTO


def _supports_ep_catalog() -> bool:
    return sys.platform == "win32" and sys.getwindowsversion().build >= _EP_CATALOG_MIN_BUILD


def _is_physical_gpu(device: OrtEpDevice, ort) -> bool:
    hardware = device.device
    return hardware.type == ort.OrtHardwareDeviceType.GPU and hardware.metadata.get("is_virtual") != "1"


def _read_ep_devices(ort) -> tuple[OrtEpDevice, ...] | None:
    try:
        return tuple(ort.get_ep_devices())
    except Exception as exc:
        logger.warning(f"Windows ML device discovery failed: {exc}")
        return None


class _NativeEPCatalog:
    def __init__(self):
        self._lock = Lock()
        self._started = False
        self._devices: tuple[OrtEpDevice, ...] | None = None
        self._catalog: EpCatalog | None = None

    def devices(self, ort, native_providers: frozenset[str], *, allow_openvino_npu: bool) -> tuple[OrtEpDevice, ...]:
        if self._devices is None or (native_providers and not self._started):
            with self._lock:
                if self._devices is None:
                    self._devices = _read_ep_devices(ort) or ()
                if native_providers and not self._started:
                    self._started = True
                    if _supports_ep_catalog():
                        try:
                            Thread(
                                target=self._prepare_providers,
                                args=(ort, native_providers, allow_openvino_npu),
                                name="WindowsMLCatalog",
                                daemon=True,
                            ).start()
                        except RuntimeError as exc:
                            logger.warning(f"Windows ML provider discovery could not start: {exc}")
        return self._devices

    def _prepare_providers(self, ort, native_providers: frozenset[str], allow_openvino_npu: bool) -> None:
        try:
            from windowsml import EpCatalog, EpReadyState

            # Keep the catalog alive while ORT sessions may load dependencies from the EP packages.
            self._catalog = catalog = EpCatalog()
            gpu_vendors = {ep.device.vendor_id for ep in self._devices or () if _is_physical_gpu(ep, ort)}
            providers = []
            for provider in catalog.find_all_providers():
                try:
                    name = provider.name.casefold()
                    if name in native_providers:
                        providers.append((provider.ready_state, name, provider))
                except Exception as exc:
                    logger.warning(f"Windows ML could not query a catalog provider: {exc}")

            prepared = set()
            for state, name, provider in sorted(providers, key=lambda entry: (entry[0].value, entry[1] == _MIGRAPHX)):
                if name in prepared:
                    continue
                if state == EpReadyState.NotPresent:
                    if name == _OPENVINO and not allow_openvino_npu and gpu_vendors and 0x8086 not in gpu_vendors:
                        continue  # OpenVINO can appear in the catalog for an Intel CPU alone.
                    if name == _MIGRAPHX and _AMD_GPU in prepared:
                        continue  # Reuse a modern AMD EP when the legacy package needs a separate download.
                try:
                    logger.info(f"Windows ML preparing {name} ({state.name})")
                    provider.ensure_ready()
                    library_path = provider.library_path
                    if not library_path:
                        raise RuntimeError("catalog returned no provider library")
                    ort.register_execution_provider_library(provider.name, library_path)
                    prepared.add(name)
                    devices = _read_ep_devices(ort)
                    if devices is not None:
                        # Publish the new snapshot after registration. Inference can keep using the previous one.
                        self._devices = devices
                    logger.info(f"Windows ML registered {provider.name}")
                except Exception as exc:
                    logger.warning(f"Windows ML could not prepare or register {name}: {exc}")
        except Exception as exc:
            logger.warning(f"Windows ML provider catalog unavailable: {exc}")


_native_catalog = _NativeEPCatalog()


def _device_priority(ep: OrtEpDevice, ort) -> tuple[bool, bool, int, bool]:
    name = ep.ep_name.casefold()
    rank = ep.device.metadata.get("DxgiHighPerformanceIndex", "")
    return (
        ep.device.type != ort.OrtHardwareDeviceType.NPU,
        name == _DIRECTML.casefold(),
        int(rank) if rank.isdecimal() else sys.maxsize,
        name == _MIGRAPHX,
    )


def _device_identity(ep: OrtEpDevice | None) -> tuple[str, str, int, str]:
    if ep is None:
        return _CPU.casefold(), "CPU", 0, ""
    hardware = ep.device
    adapter = hardware.metadata.get("LUID") or ep.ep_options.get("device_id") or str(hardware.device_id)
    return ep.ep_name.casefold(), hardware.type.name, hardware.vendor_id, adapter


def _device_description(ep: OrtEpDevice | None) -> str:
    if ep is None:
        return _CPU
    hardware = ep.device
    name = hardware.metadata.get("Description") or hardware.vendor
    adapter = hardware.metadata.get("DxgiAdapterNumber", hardware.device_id)
    return f"{ep.ep_name} on {name} ({hardware.type.name}, device {adapter})"


class WindowsMLSession:
    """Select an EP per model and retry the same input on the next candidate after failure."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        backend: WindowsMLBackend = WindowsMLBackend.AUTO,
        free_dimensions: dict[str, int] | None = None,
        npu_free_dimensions: dict[str, int] | None = None,
        cpu_threads: int = 2,
    ):
        if sys.platform != "win32":
            raise WindowsMLInferenceError("Windows ML requires Windows")

        import onnxruntime as ort

        self._ort = ort
        self._model_path = Path(model_path).resolve()
        self._backend = backend
        self._gpu_providers = _GPU_PROVIDERS.get(backend, frozenset())
        self._npu_providers = _NPU_PROVIDERS.get(backend, frozenset())
        self._free_dimensions = free_dimensions or {}
        self._npu_free_dimensions = npu_free_dimensions or {}
        self._cpu_threads = cpu_threads
        self._lock = Lock()
        self._snapshot: tuple[OrtEpDevice, ...] | None = None
        self._devices: list[OrtEpDevice] = []
        self._failed: set[tuple[str, str, int, str]] = set()
        self._last_error = ""
        self._device: OrtEpDevice | None = None
        self._session: InferenceSession | None = None
        self._refresh_devices()
        self._select_session()

    def _refresh_devices(self) -> bool:
        if self._backend is WindowsMLBackend.CPU:
            return False
        snapshot = _native_catalog.devices(
            self._ort, self._gpu_providers | self._npu_providers, allow_openvino_npu=_OPENVINO in self._npu_providers
        )
        if snapshot is self._snapshot:
            return False
        self._snapshot = snapshot
        self._devices = sorted(filter(self._supports_device, snapshot), key=lambda ep: _device_priority(ep, self._ort))
        return True

    def _is_npu(self, device: OrtEpDevice | None) -> bool:
        return device is not None and device.device.type == self._ort.OrtHardwareDeviceType.NPU

    def _supports_device(self, device: OrtEpDevice) -> bool:
        name = device.ep_name.casefold()
        if self._is_npu(device):
            return name in self._npu_providers
        return (name == _DIRECTML.casefold() or name in self._gpu_providers) and _is_physical_gpu(device, self._ort)

    def _create_session(self, device: OrtEpDevice | None) -> InferenceSession:
        options = self._ort.SessionOptions()
        options.execution_mode = self._ort.ExecutionMode.ORT_SEQUENTIAL
        options.intra_op_num_threads = self._cpu_threads
        dimensions = self._free_dimensions
        if self._is_npu(device):
            dimensions = dimensions | self._npu_free_dimensions
        for dimension, size in dimensions.items():
            options.add_free_dimension_override_by_name(dimension, size)
        if device is None:
            return self._ort.InferenceSession(
                self._model_path, sess_options=options, providers=[_CPU], enable_fallback=False
            )

        name = device.ep_name.casefold()
        if name == _DIRECTML.casefold():
            options.enable_mem_pattern = False
        options.add_session_config_entry("session.record_ep_graph_assignment_info", "1")
        # OCR inputs have varying widths and batch sizes. Leave CUDA Graph for fixed-size inputs.
        provider_options = {"enable_cuda_graph": "0"} if name == _NVIDIA_GPU and not self._free_dimensions else {}
        options.add_provider_for_devices([device], provider_options)
        # ONNX Runtime may assign individual operators to CPU. Session retries are handled here.
        session = self._ort.InferenceSession(self._model_path, sess_options=options, enable_fallback=False)
        if not any(part.ep_name.casefold() == name for part in session.get_provider_graph_assignment_info()):
            raise WindowsMLInferenceError("model has no operators assigned to the selected hardware EP")
        return session

    def _select_session(self) -> None:
        for device in [*self._devices, None]:
            key = _device_identity(device)
            if key in self._failed:
                continue
            if self._session is not None and _device_identity(self._device) == key:
                return
            try:
                session = self._create_session(device)
            except Exception as exc:
                self._record_failure(device, "load", exc)
            else:
                self._device = device
                self._session = session
                logger.info(f"Windows ML loaded {self._model_path.name} with {_device_description(device)}")
                return
        raise WindowsMLInferenceError(
            f"Windows ML exhausted all backends for {self._model_path.name}: {self._last_error}"
        )

    def _record_failure(self, device: OrtEpDevice | None, operation: str, exc: Exception) -> None:
        self._failed.add(_device_identity(device))
        self._last_error = str(exc)
        logger.warning(
            f"Windows ML could not {operation} {self._model_path.name} with {_device_description(device)}: {exc}"
        )

    def get_inputs(self):
        assert self._session is not None
        return self._session.get_inputs()

    def get_outputs(self):
        assert self._session is not None
        return self._session.get_outputs()

    def run(self, output_names, input_feed, *, run_on_npu=None):
        # DirectML sessions only support one concurrent Run.
        with self._lock:
            previous = self._device, self._session
            if self._refresh_devices() or self._session is None:
                self._select_session()
            while self._session is not None:
                try:
                    if run_on_npu is not None and self._is_npu(self._device):
                        return run_on_npu(self._session, output_names, input_feed)
                    return self._session.run(output_names, input_feed)
                except Exception as exc:
                    self._record_failure(self._device, "run", exc)
                    # Keep the working session until a newly registered EP can run the model.
                    if self._session is previous[1]:
                        previous = None, None
                    self._device, self._session = previous
                self._refresh_devices()
                self._select_session()
        raise WindowsMLInferenceError(f"No Windows ML session for {self._model_path.name}")
