from typing import ClassVar, override

from inference_engine import TorchRuntime
from license_kit import LicenseExpression
from model_downloader import ModelCatalog, TransformersLocation
from transformers import OmDetTurboForObjectDetection, OmDetTurboProcessor

from ...loading import TransformersCheckpointLoader
from ...settings import DetectorSettings
from .detector import OmDetTurboDetector
from .weights import OMDET_TURBO_WEIGHTS


class OmDetTurboCheckpointLoader(TransformersCheckpointLoader[OmDetTurboForObjectDetection, OmDetTurboProcessor]):
    """
    Loads OmDet-Turbo; its published checkpoint has a vision backbone of ``timm``.
    """

    WEIGHTS: ClassVar[ModelCatalog] = OMDET_TURBO_WEIGHTS

    @classmethod
    @override
    def load_parts(cls, location: TransformersLocation) -> tuple[OmDetTurboForObjectDetection, OmDetTurboProcessor]:
        model: OmDetTurboForObjectDetection = cls._load_model(location, (OmDetTurboForObjectDetection,))
        return model, OmDetTurboProcessor.from_pretrained(**location.keywords)

    @classmethod
    @override
    def _detector(
        cls,
        settings: DetectorSettings,
        license: LicenseExpression,
        runtime: TorchRuntime,
        model: OmDetTurboForObjectDetection,
        processor: OmDetTurboProcessor,
    ) -> OmDetTurboDetector:
        runtime.prepare_model(model)
        return OmDetTurboDetector(settings=settings, license=license, processor=processor, model=model, runtime=runtime)
