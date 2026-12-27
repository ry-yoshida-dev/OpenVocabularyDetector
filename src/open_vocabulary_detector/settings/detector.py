from dataclasses import dataclass, field

from inference_engine import RuntimeSettings
from model_downloader import WeightsSettings

from ..backends import DetectorBackend
from .thresholds import DetectionThresholds


@dataclass(frozen=True, kw_only=True)
class DetectorSettings:
    """
    Everything ``DetectorLoader`` needs to load and run a detector: the ``detector`` section of a configuration.

    The fields are the same for every backend and map one-to-one onto the YAML presets in this package, so any
    dataclass builder turns a preset into settings (enums are written by value).

    Attributes
    ----------
    backend : DetectorBackend
        Detector family able to load ``weights``.
    weights : WeightsSettings
        Which weights to load: those the backend pins, another ``transformers`` checkpoint, or, for ``YOLO_WORLD`` and
        ``YOLOE``, an Ultralytics asset name or a local ``.pt`` file. With ``execution.runtime`` ``ONNX`` or
        ``TRITON``, ``name`` is a directory written by ``DetectorExporter`` and ``license`` that of the weights the
        export was made from.
    thresholds : DetectionThresholds
        Post-processing thresholds.
    execution : RuntimeSettings
        How the detector runs, whatever the model: device, precision, images per forward pass, and PyTorch, ONNX
        Runtime or Triton. ``YOLO_WORLD`` and ``YOLOE`` run in ``float32`` or ``float16`` only, and only ``OWL_VIT``
        runs in ONNX Runtime and Triton.
    """

    backend: DetectorBackend
    weights: WeightsSettings
    thresholds: DetectionThresholds
    execution: RuntimeSettings = field(default_factory=RuntimeSettings)
