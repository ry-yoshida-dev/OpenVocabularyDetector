from typing import ClassVar, override

from inference_engine import Precision, TorchDevicePlacement
from license_kit import LicenseExpression
from model_downloader import ModelCatalog, ModelDownloader
from ultralytics.models.yolo.model import YOLOE, YOLOWorld

from ...settings import DetectorSettings
from ..backend import DetectorBackend
from ..checkpoint_loader import CheckpointLoader
from .detector import UltralyticsDetector
from .detectors import YoloEDetector, YoloWorldDetector


class UltralyticsCheckpointLoader(CheckpointLoader):
    """
    Loads the YOLO-World and YOLOE files Ultralytics publishes, or local ones.

    Their files are pickles of whole model objects, whose classes the scan of ``ModelDownloader`` refuses, so none is
    declared: Ultralytics downloads its assets by name and unpickles them, and the settings state their license.
    """

    WEIGHTS: ClassVar[ModelCatalog] = ModelCatalog(())

    @classmethod
    @override
    def load(
        cls, settings: DetectorSettings, model_downloader: ModelDownloader
    ) -> UltralyticsDetector[YOLOE] | UltralyticsDetector[YOLOWorld]:
        if settings.execution.precision is Precision.BFLOAT16:
            raise ValueError("Ultralytics runs in float32 or float16 only; bfloat16 is not supported.")
        if settings.weights.revision is not None or settings.weights.is_pickle_allowed:
            raise ValueError(f"revision and is_pickle_allowed are for transformers checkpoints. got {settings.weights}")
        license: LicenseExpression = model_downloader.check_use(cls.WEIGHTS, settings.weights)
        placement: TorchDevicePlacement = TorchDevicePlacement(settings.execution.device, settings.execution.precision)
        if settings.backend is DetectorBackend.YOLOE:
            return YoloEDetector(
                settings=settings, license=license, model=YOLOE(settings.weights.name), placement=placement
            )
        return YoloWorldDetector(
            settings=settings, license=license, model=YOLOWorld(settings.weights.name), placement=placement
        )
