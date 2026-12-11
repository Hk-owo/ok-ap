import json
import sys
import unittest
from copy import deepcopy
from enum import IntEnum
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import cv2
import numpy as np
from ok import og
from ok.task.TaskExecutor import TaskExecutor
from ok.util.config import Config
from ok.util.GlobalConfig import GlobalConfig

from src.config import config
from src.core import inference
from src.core.inference import (
    INFERENCE_BACKEND,
    INFERENCE_CONFIG_KEY_MIGRATIONS,
    INFERENCE_OPTIONS,
    WINDOWS_ML_ACCELERATION,
    WindowsMLBackend,
    WindowsMLInferenceError,
    WindowsMLSession,
    windows_ml_backend,
)
from src.core.ocr_inference import WindowsMLOcr, _FixedShapeOcrInput
from src.yolo.loader import YoloModelLoader
from src.yolo.models import SHINY_MODEL_KEY


class TestGpuInference(unittest.TestCase):
    def setUp(self):
        self.folder = self.enterContext(TemporaryDirectory())
        self.enterContext(patch.object(Config, "config_folder", self.folder))
        self.addCleanup(windows_ml_backend.cache_clear)
        self.settings = GlobalConfig(config["global_configs"])

    def create_ocr(self):
        executor = TaskExecutor.__new__(TaskExecutor)
        executor.config = dict(config)
        executor.global_config = self.settings
        return executor._create_ocr_lib("default")

    def test_default_on_and_auto_then_changes_take_effect_after_restart(self):
        settings = self.settings.get_config(INFERENCE_OPTIONS.name)
        self.assertIs(settings[WINDOWS_ML_ACCELERATION], True)
        self.assertEqual(settings[INFERENCE_BACKEND], WindowsMLBackend.AUTO.value)
        default_factory = self.enterContext(patch("onnxocr.onnx_paddleocr.ONNXPaddleOcr"))
        winml_factory = self.enterContext(patch("src.core.ocr_inference.WindowsMLOcr"))
        self.assertIs(self.create_ocr(), winml_factory.return_value)
        self.assertEqual(winml_factory.call_args.kwargs["backend"], WindowsMLBackend.AUTO)
        settings[INFERENCE_BACKEND] = WindowsMLBackend.DIRECTML.value
        self.assertIs(self.create_ocr(), winml_factory.return_value)
        self.assertEqual(winml_factory.call_args.kwargs["backend"], WindowsMLBackend.AUTO)

        self.settings = GlobalConfig(config["global_configs"])
        self.assertIs(self.create_ocr(), winml_factory.return_value)
        self.assertEqual(winml_factory.call_args.kwargs["backend"], WindowsMLBackend.DIRECTML)

        self.settings.get_config(INFERENCE_OPTIONS.name)[WINDOWS_ML_ACCELERATION] = False
        self.settings = GlobalConfig(config["global_configs"])
        self.assertIs(self.create_ocr(), default_factory.return_value)

    def test_migrates_legacy_switch_before_framework_applies_new_defaults(self):
        (old_key,) = INFERENCE_CONFIG_KEY_MIGRATIONS
        settings_path = Path(self.folder, f"{INFERENCE_OPTIONS.name}.json")
        options = deepcopy(config["global_configs"])
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                settings_path.write_text(
                    json.dumps({old_key: enabled, INFERENCE_BACKEND: "Obsolete"}), encoding="utf-8"
                )
                settings = GlobalConfig(options).get_config(INFERENCE_OPTIONS.name)
                self.assertIs(settings[WINDOWS_ML_ACCELERATION], enabled)
                self.assertEqual(settings[INFERENCE_BACKEND], WindowsMLBackend.AUTO.value)
                self.assertEqual(json.loads(settings_path.read_text(encoding="utf-8")), dict(settings))

        settings_path.write_text(json.dumps({old_key: True, WINDOWS_ML_ACCELERATION: False}), encoding="utf-8")
        settings = GlobalConfig(options).get_config(INFERENCE_OPTIONS.name)
        self.assertIs(settings[WINDOWS_ML_ACCELERATION], False)

    def test_ocr_uses_original_backend_if_gpu_cannot_load(self):
        default_factory = self.enterContext(patch("onnxocr.onnx_paddleocr.ONNXPaddleOcr"))
        gpu_factory = self.enterContext(
            patch("src.core.ocr_inference.WindowsMLSession", side_effect=WindowsMLInferenceError("no runtime"))
        )
        self.assertIs(self.create_ocr(), default_factory.return_value)
        gpu_factory.assert_called_once()
        default_factory.assert_called_once()

    def test_cpu_ocr_preference_falls_back_to_openvino_cpu(self):
        self.settings.get_config(INFERENCE_OPTIONS.name)[INFERENCE_BACKEND] = WindowsMLBackend.CPU.value
        openvino_factory = self.enterContext(patch("onnxocr.onnx_paddleocr.ONNXPaddleOcr"))
        winml_session = self.enterContext(
            patch("src.core.ocr_inference.WindowsMLSession", side_effect=WindowsMLInferenceError("no runtime"))
        )
        self.assertIs(self.create_ocr(), openvino_factory.return_value)
        self.assertEqual(winml_session.call_args.kwargs["backend"], WindowsMLBackend.CPU)
        openvino_factory.assert_called_once()
        self.assertIs(openvino_factory.call_args.kwargs["use_npu"], False)
        self.assertIs(openvino_factory.call_args.kwargs["use_openvino"], True)

    def test_ocr_retries_current_request_and_keeps_fallback(self):
        self.settings.get_config(INFERENCE_OPTIONS.name)[INFERENCE_BACKEND] = WindowsMLBackend.AMD.value
        default_factory = self.enterContext(patch("onnxocr.onnx_paddleocr.ONNXPaddleOcr"))
        gpu = Mock()
        gpu.get_inputs.return_value = [SimpleNamespace(name="x")]
        gpu.get_outputs.return_value = [SimpleNamespace(name="output")]
        gpu.run.side_effect = WindowsMLInferenceError("all Windows ML backends failed")
        gpu_factory = self.enterContext(patch("src.core.ocr_inference.WindowsMLSession", return_value=gpu))

        ocr = self.create_ocr()
        self.assertIsInstance(ocr, WindowsMLOcr)
        self.assertEqual([Path(call.args[0]).name for call in gpu_factory.call_args_list], ["det.onnx", "rec.onnx"])
        self.assertEqual([call.kwargs["backend"] for call in gpu_factory.call_args_list], [WindowsMLBackend.AMD] * 2)
        self.assertEqual(
            [call.kwargs["npu_free_dimensions"] for call in gpu_factory.call_args_list],
            [
                {"DynamicDimension.0": 1, "DynamicDimension.1": 960, "DynamicDimension.2": 960},
                {"DynamicDimension.0": 1, "DynamicDimension.1": 960},
            ],
        )
        default_factory.assert_not_called()

        frame = cv2.imread(str(Path(__file__).parent / "fixtures" / "commission" / "zh_power_69.png"))
        fallback = default_factory.return_value
        for _ in range(2):
            self.assertIs(ocr.ocr(frame, det=False, cls=False), fallback.ocr.return_value)
        self.assertEqual(fallback.ocr.call_count, 2)
        self.assertIs(fallback.ocr.call_args.args[0], frame)
        self.assertEqual(fallback.ocr.call_args.kwargs, {"det": False, "rec": True, "cls": False})
        default_factory.assert_called_once()
        gpu.run.assert_called_once()

    def test_npu_ocr_restores_detection_maps_and_keeps_recognition_batch_order(self):
        session = Mock()
        session.get_outputs.return_value = [SimpleNamespace(name="out")]
        session.run.return_value = [np.ones((1, 1, 64, 64), dtype=np.float32)]
        detector = _FixedShapeOcrInput(session, ["out"], "det.onnx", (1, 3, 64, 64))
        (maps,) = detector.run(["out"], {"x": np.zeros((1, 3, 32, 64), dtype=np.float32)})
        self.assertEqual(session.run.call_args.args[1]["x"].shape, (1, 3, 64, 64))
        self.assertEqual(maps.shape, (1, 1, 32, 64))

        session.reset_mock()
        session.run.side_effect = lambda _names, feed: [feed["x"][:, 0, 0, :2]]
        recognizer = _FixedShapeOcrInput(session, ["out"], "rec.onnx", (1, 3, 48, 64))
        batch = np.ones((2, 3, 48, 32), dtype=np.float32)
        batch[1] *= 2
        (results,) = recognizer.run(["out"], {"x": batch})
        self.assertEqual([entry.args[1]["x"].shape for entry in session.run.call_args_list], [(1, 3, 48, 64)] * 2)
        np.testing.assert_array_equal(results, [[1, 1], [2, 2]])

    def test_yolo_retries_current_frame_with_openvino_and_keeps_fallback(self):
        frame = cv2.imread(str(Path(__file__).parent / "fixtures" / "kibo" / "shiny_field.jpg"))
        settings = self.settings.get_config(INFERENCE_OPTIONS.name)
        settings[WINDOWS_ML_ACCELERATION] = False
        expected_loader = YoloModelLoader()
        with patch.object(og, "global_config", self.settings):
            expected = expected_loader.get_detector(SHINY_MODEL_KEY).detect(frame, threshold=0.25)
        self.addCleanup(expected_loader.release)
        self.assertTrue(expected)

        settings[WINDOWS_ML_ACCELERATION] = True
        settings[INFERENCE_BACKEND] = WindowsMLBackend.DIRECTML.value
        self.settings = GlobalConfig(config["global_configs"])
        gpu = Mock()
        gpu.get_inputs.return_value = [SimpleNamespace(name="images", shape=[1, 3, "height", "width"])]
        gpu.run.side_effect = WindowsMLInferenceError("all Windows ML backends failed")
        self.enterContext(patch.object(og, "global_config", self.settings))
        gpu_factory = self.enterContext(patch("src.yolo.openvino_detector.WindowsMLSession", return_value=gpu))
        loader = YoloModelLoader()
        self.addCleanup(loader.release)
        for _ in range(2):
            actual = loader.get_detector(SHINY_MODEL_KEY).detect(frame, threshold=0.25)
            self.assertEqual(
                [(box.x, box.y, box.width, box.height, box.name) for box in actual],
                [(box.x, box.y, box.width, box.height, box.name) for box in expected],
            )
        self.assertEqual(
            [c.kwargs["free_dimensions"] for c in gpu_factory.call_args_list],
            # The 1280x767 fixture scales to 960x575 before rectangular padding.
            [{"batch": 1, "height": 256, "width": 256}, {"batch": 1, "height": 576, "width": 960}],
        )
        self.assertTrue(all(c.kwargs["backend"] == WindowsMLBackend.DIRECTML for c in gpu_factory.call_args_list))
        self.assertEqual(gpu.run.call_count, 2)  # One failed attempt per model, then both reuse OpenVINO.


class HardwareType(IntEnum):
    CPU = 0
    GPU = 1
    NPU = 2


class TestWindowsMLSession(unittest.TestCase):
    DML = "DmlExecutionProvider"
    NVIDIA = "NvTensorRTRTXExecutionProvider"
    AMD = "AMDGPUExecutionProvider"
    INTEL = "OpenVINOExecutionProvider"
    VITIS_AI = "VitisAIExecutionProvider"
    CPU = "CPUExecutionProvider"

    def setUp(self):
        self.ort = Mock()
        self.ort.OrtHardwareDeviceType = HardwareType
        self.ort.get_ep_devices.return_value = []
        self.enterContext(patch.dict(sys.modules, {"onnxruntime": self.ort}))
        self.enterContext(patch.object(sys, "platform", "win32"))
        self.windows_version = self.enterContext(
            patch.object(sys, "getwindowsversion", return_value=SimpleNamespace(build=19045), create=True)
        )
        self.enterContext(patch.object(inference, "_native_catalog", inference._NativeEPCatalog()))

    @staticmethod
    def device(provider, priority=0, *, kind="gpu", virtual=False, vendor_id=0x10DE):
        return SimpleNamespace(
            ep_name=provider,
            ep_options={"device_id": str(priority)},
            device=SimpleNamespace(
                type=HardwareType[kind.upper()],
                vendor="test",
                vendor_id=vendor_id,
                device_id=priority,
                metadata={"DxgiHighPerformanceIndex": str(priority), "is_virtual": str(int(virtual))},
            ),
        )

    @staticmethod
    def session_for(provider):
        session = Mock()
        session.get_provider_graph_assignment_info.return_value = [SimpleNamespace(ep_name=provider)]
        return session

    def test_directml_prefers_physical_gpu_and_skips_cpu_only_graph_on_older_windows(self):
        worker = self.enterContext(patch.object(inference, "Thread"))
        fast_gpu, slow_gpu = self.device(self.DML, 1), self.device(self.DML, 2)
        self.ort.get_ep_devices.return_value = [
            slow_gpu,
            self.device(self.DML, kind="npu"),
            self.device(self.DML, virtual=True),
            fast_gpu,
        ]
        fast, slow = self.session_for(self.CPU), self.session_for(self.DML)
        self.ort.InferenceSession.side_effect = [fast, slow]

        session = WindowsMLSession("model.onnx", free_dimensions={"width": 256})
        self.assertIs(session.run(None, {}), slow.run.return_value)
        worker.assert_not_called()
        self.assertEqual(
            self.ort.SessionOptions.return_value.add_provider_for_devices.call_args_list,
            [call([fast_gpu], {}), call([slow_gpu], {})],
        )
        options = self.ort.SessionOptions.return_value
        self.assertFalse(options.enable_mem_pattern)
        self.assertIs(options.execution_mode, self.ort.ExecutionMode.ORT_SEQUENTIAL)

    def test_vendor_gpu_first_then_directml_then_cpu_on_the_same_input(self):
        nvidia = self.device(self.NVIDIA, 2)
        amd = self.device(self.AMD, 3, vendor_id=0x1002)
        dml = self.device(self.DML, 0)
        self.ort.get_ep_devices.return_value = [dml, amd, self.device(self.INTEL, kind="cpu"), nvidia]
        native, common, cpu = (self.session_for(name) for name in (self.NVIDIA, self.DML, self.CPU))
        self.ort.InferenceSession.side_effect = [native, RuntimeError("AMD could not compile this model"), common, cpu]
        native.run.side_effect = RuntimeError("native provider failed")
        common.run.side_effect = RuntimeError("device removed")

        session = WindowsMLSession("rec.onnx")
        feeds = {"image": object()}
        for _ in range(2):
            self.assertIs(session.run(["text"], feeds), cpu.run.return_value)
        native.run.assert_called_once_with(["text"], feeds)
        common.run.assert_called_once_with(["text"], feeds)
        self.assertEqual(cpu.run.call_args_list, [call(["text"], feeds)] * 2)
        self.assertEqual(
            self.ort.SessionOptions.return_value.add_provider_for_devices.call_args_list,
            [call([nvidia], {"enable_cuda_graph": "0"}), call([amd], {}), call([dml], {})],
        )
        self.assertEqual(self.ort.InferenceSession.call_args.kwargs["providers"], [self.CPU])
        self.assertTrue(
            all(attempt.kwargs["enable_fallback"] is False for attempt in self.ort.InferenceSession.call_args_list)
        )

    def test_auto_tries_npu_first_then_gpu_with_the_same_openvino_provider(self):
        gpu = self.device(self.INTEL, 1, vendor_id=0x8086)
        npu = self.device(self.INTEL, 1, kind="npu", vendor_id=0x8086)
        vitis = self.device(self.VITIS_AI, kind="npu", vendor_id=0x1002)
        self.ort.get_ep_devices.return_value = [self.device(self.DML), gpu, npu, vitis]
        intel_npu, intel_gpu = self.session_for(self.INTEL), self.session_for(self.INTEL)
        self.ort.InferenceSession.side_effect = [self.session_for(self.CPU), intel_npu, intel_gpu]
        intel_npu.run.side_effect = RuntimeError("NPU execution failed")

        session = WindowsMLSession("shiny.onnx", free_dimensions={"batch": 1})
        feed = {"images": object()}
        for _ in range(2):
            self.assertIs(session.run(None, feed), intel_gpu.run.return_value)
        intel_npu.run.assert_called_once_with(None, feed)
        self.assertEqual(intel_gpu.run.call_args_list, [call(None, feed)] * 2)
        self.assertEqual(
            self.ort.SessionOptions.return_value.add_provider_for_devices.call_args_list,
            [call([vitis], {}), call([npu], {}), call([gpu], {})],
        )

    def test_selected_intel_npu_uses_fixed_dimensions_and_fallback_gets_original_input(self):
        self.windows_version.return_value = SimpleNamespace(build=26100)
        worker = self.enterContext(patch.object(inference, "Thread"))
        intel = self.device(self.INTEL, kind="npu", vendor_id=0x8086)
        dml = self.device(self.DML)
        self.ort.get_ep_devices.return_value = [
            self.device(self.VITIS_AI, kind="npu"),
            self.device(self.INTEL),
            dml,
            intel,
        ]
        npu, common = self.session_for(self.INTEL), self.session_for(self.DML)
        npu_options, common_options = Mock(), Mock()
        self.ort.SessionOptions.side_effect = [npu_options, common_options]
        self.ort.InferenceSession.side_effect = [npu, common]

        session = WindowsMLSession("det.onnx", backend=WindowsMLBackend.INTEL_NPU, npu_free_dimensions={"height": 960})
        feed = {"image": object()}
        adapter = Mock(side_effect=RuntimeError("fixed NPU input failed"))
        self.assertIs(session.run(None, feed, run_on_npu=adapter), common.run.return_value)
        adapter.assert_called_once_with(npu, None, feed)
        common.run.assert_called_once_with(None, feed)
        npu_options.add_free_dimension_override_by_name.assert_called_once_with("height", 960)
        common_options.add_free_dimension_override_by_name.assert_not_called()
        npu_options.add_provider_for_devices.assert_called_once_with([intel], {})
        common_options.add_provider_for_devices.assert_called_once_with([dml], {})
        self.assertEqual(worker.call_args.kwargs["args"][1:], ({"openvinoexecutionprovider"}, True))

    def test_uses_cpu_if_device_enumeration_fails_and_reports_cpu_failure(self):
        self.ort.get_ep_devices.side_effect = OSError("device enumeration failed")
        cpu = self.session_for(self.CPU)
        self.ort.InferenceSession.return_value = cpu
        cpu.run.side_effect = RuntimeError("CPU inference failed")

        session = WindowsMLSession("model.onnx")
        with self.assertRaisesRegex(WindowsMLInferenceError, "CPU inference failed"):
            session.run(None, {})
        self.ort.InferenceSession.assert_called_once()
        self.assertEqual(self.ort.InferenceSession.call_args.kwargs["providers"], [self.CPU])

    def test_manual_cpu_skips_all_gpu_discovery(self):
        self.windows_version.return_value = SimpleNamespace(build=26100)
        worker = self.enterContext(patch.object(inference, "Thread"))
        cpu = self.session_for(self.CPU)
        self.ort.InferenceSession.return_value = cpu
        session = WindowsMLSession("model.onnx", backend=WindowsMLBackend.CPU)
        self.assertIs(session.run(None, {}), cpu.run.return_value)
        self.assertEqual(self.ort.InferenceSession.call_args.kwargs["providers"], [self.CPU])
        self.ort.get_ep_devices.assert_not_called()
        worker.assert_not_called()

    def test_manual_directml_skips_catalog_and_vendor_gpu(self):
        self.windows_version.return_value = SimpleNamespace(build=26100)
        worker = self.enterContext(patch.object(inference, "Thread"))
        dml = self.device(self.DML)
        self.ort.get_ep_devices.return_value = [self.device(self.NVIDIA), dml]
        self.ort.InferenceSession.return_value = common = self.session_for(self.DML)
        session = WindowsMLSession("model.onnx", backend=WindowsMLBackend.DIRECTML)
        self.assertIs(session.run(None, {}), common.run.return_value)
        self.ort.SessionOptions.return_value.add_provider_for_devices.assert_called_once_with([dml], {})
        worker.assert_not_called()

    def test_manual_vendor_limits_catalog_and_falls_back_to_directml(self):
        self.windows_version.return_value = SimpleNamespace(build=26100)
        worker = self.enterContext(patch.object(inference, "Thread"))
        amd, dml = self.device(self.AMD, vendor_id=0x1002), self.device(self.DML)
        self.ort.get_ep_devices.return_value = [self.device(self.NVIDIA), dml, amd]
        common = self.session_for(self.DML)
        self.ort.InferenceSession.side_effect = [RuntimeError("AMD could not compile this model"), common]
        session = WindowsMLSession("model.onnx", backend=WindowsMLBackend.AMD)
        self.assertIs(session.run(None, {}), common.run.return_value)
        self.assertEqual(
            self.ort.SessionOptions.return_value.add_provider_for_devices.call_args_list,
            [call([amd], {}), call([dml], {})],
        )
        self.assertEqual(worker.call_args.kwargs["args"][1], {"amdgpuexecutionprovider", "migraphxexecutionprovider"})

    def test_reuses_existing_fallback_if_new_vendor_session_fails_on_its_first_run(self):
        dml, nvidia = self.device(self.DML), self.device(self.NVIDIA)
        devices = self.enterContext(patch.object(inference._native_catalog, "devices", return_value=(dml,)))
        common, native = self.session_for(self.DML), self.session_for(self.NVIDIA)
        self.ort.InferenceSession.side_effect = [common, native]
        native.run.side_effect = RuntimeError("first run failed")

        session = WindowsMLSession("model.onnx")
        feeds = {"images": object()}
        devices.return_value = (dml, nvidia)
        for _ in range(2):
            self.assertIs(session.run(None, feeds), common.run.return_value)
        native.run.assert_called_once_with(None, feeds)
        self.assertEqual(common.run.call_args_list, [call(None, feeds)] * 2)
        self.assertEqual(self.ort.InferenceSession.call_count, 2)

    def test_catalog_prepares_providers_in_background_and_promotes_existing_model(self):
        class ReadyState(IntEnum):
            Ready = 0
            NotPresent = 2

        self.windows_version.return_value = SimpleNamespace(build=26100)
        intel = Mock(ready_state=ReadyState.NotPresent, library_path="intel.dll")
        intel.name = self.INTEL
        amd = Mock(ready_state=ReadyState.Ready)
        amd.name = self.AMD
        amd.ensure_ready.side_effect = OSError("installed AMD provider is broken")
        qnn = Mock()
        qnn.name = "QNNExecutionProvider"
        pending, downloaded = Event(), Event()

        def download():
            pending.set()
            if not downloaded.wait(5):
                raise TimeoutError("test did not release the download")

        intel.ensure_ready.side_effect = download
        winml = SimpleNamespace(EpReadyState=ReadyState, EpCatalog=Mock())
        winml.EpCatalog.return_value.find_all_providers.return_value = [intel, qnn, amd]
        self.enterContext(patch.dict(sys.modules, {"windowsml": winml}))
        dml = self.device(self.DML)
        self.ort.get_ep_devices.side_effect = [[dml], [dml, self.device(self.INTEL, kind="npu", vendor_id=0x8086)]]
        common, native = self.session_for(self.DML), self.session_for(self.INTEL)
        self.ort.InferenceSession.side_effect = [common, native]
        # Capture the real thread so the test can wait for the published device list.
        threads = []

        def start_worker(*args, **kwargs):
            thread = Thread(*args, **kwargs)
            threads.append(thread)
            return thread

        worker = self.enterContext(patch.object(inference, "Thread", side_effect=start_worker))
        try:
            session = WindowsMLSession("det.onnx")
            self.assertTrue(pending.wait(5))
            self.assertIs(session.run(None, {}), common.run.return_value)
        finally:
            downloaded.set()
            for thread in threads:
                thread.join(5)

        self.assertFalse(threads[0].is_alive())
        self.assertIs(session.run(None, {}), native.run.return_value)
        amd.ensure_ready.assert_called_once()
        qnn.ensure_ready.assert_not_called()
        self.ort.register_execution_provider_library.assert_called_once_with(intel.name, intel.library_path)
        winml.EpCatalog.assert_called_once()
        worker.assert_called_once()
