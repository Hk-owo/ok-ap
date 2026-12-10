from collections.abc import Callable
from functools import partial
from threading import Lock
from types import SimpleNamespace

from ok import Logger
from onnxocr.onnx_paddleocr import ONNXPaddleOcr
from onnxocr.predict_base import PredictBase
from onnxocr.predict_det import TextDetector
from onnxocr.predict_rec import TextRecognizer

from src.core.inference import WindowsMLBackend, WindowsMLInferenceError, WindowsMLSession

logger = Logger.get_logger(__name__)


class _FixedShapeOcrInput(PredictBase):
    def __init__(self, session, output_names, model_dir, shape):
        # Reuse onnxocr's NPU input padding, batching and detection-map restoration.
        self.is_openvino = True
        self.force_shape = shape
        self.model_dir = str(model_dir)
        self.session = SimpleNamespace(outputs=session.get_outputs())
        self._infer = partial(session.run, output_names)

    def _run_openvino_async(self, input_feed):
        return self._infer(input_feed)


class _WindowsMLPredictor(PredictBase):
    session: WindowsMLSession
    _backend: WindowsMLBackend
    _npu_shape: tuple[int, int, int, int]
    _npu_dynamic_axes: tuple[int, ...]

    # TextDetector and TextRecognizer call PredictBase.__init__ via super().
    def __init__(self, model_dir, *_):
        self.is_openvino = False
        self._model_dir = model_dir
        # PP-OCRv6 numbers the symbolic input axes in order.
        dimensions = {
            f"DynamicDimension.{index}": self._npu_shape[axis] for index, axis in enumerate(self._npu_dynamic_axes)
        }
        self.session = WindowsMLSession(model_dir, backend=self._backend, npu_free_dimensions=dimensions)

    def run(self, output_name, input_feed):
        return self.session.run(output_name, input_feed, run_on_npu=self._run_on_npu)

    def _run_on_npu(self, session, output_names, input_feed):
        adapter = _FixedShapeOcrInput(session, output_names, self._model_dir, self._npu_shape)
        return adapter.run(output_names, input_feed)


class _WindowsMLTextDetector(TextDetector, _WindowsMLPredictor):
    _npu_shape = (1, 3, 960, 960)
    _npu_dynamic_axes = (0, 2, 3)

    def __init__(self, params):
        self._backend = params.windows_ml_backend
        super().__init__(params)


class _WindowsMLTextRecognizer(TextRecognizer, _WindowsMLPredictor):
    _npu_shape = (1, 3, 48, 960)
    _npu_dynamic_axes = (0, 3)

    def __init__(self, params):
        self._backend = params.windows_ml_backend
        super().__init__(params)


class _WindowsMLPaddleOcr(ONNXPaddleOcr):
    def _initialize_models(self, params):
        # onnxocr-ppocrv6 0.0.1 hook. The app uses only text detection and recognition.
        self.text_detector = _WindowsMLTextDetector(params)
        self.text_recognizer = _WindowsMLTextRecognizer(params)
        self.args = params
        self.drop_score = params.drop_score
        self.use_angle_cls = False
        self.crop_image_res_index = 0


class WindowsMLOcr:
    def __init__(self, fallback_factory: Callable[[], ONNXPaddleOcr], *, backend: WindowsMLBackend):
        self._windows_ml: _WindowsMLPaddleOcr | None = _WindowsMLPaddleOcr(
            logger=logger, use_angle_cls=False, use_openvino=False, use_npu=False, windows_ml_backend=backend
        )
        self._fallback_factory = fallback_factory
        self._fallback: ONNXPaddleOcr | None = None
        self._lock = Lock()

    def ocr(self, img, det=True, rec=True, cls=True):
        # Task, notification and manual OCR calls share this fallback engine.
        with self._lock:
            if self._windows_ml is not None:
                try:
                    return self._windows_ml.ocr(img, det=det, rec=rec, cls=cls)
                except WindowsMLInferenceError as exc:
                    self._windows_ml = None
                    logger.warning(f"Windows ML OCR failed, retrying with the configured OCR backend: {exc}")
            if self._fallback is None:
                self._fallback = self._fallback_factory()
            fallback = self._fallback
        return fallback.ocr(img, det=det, rec=rec, cls=cls)
