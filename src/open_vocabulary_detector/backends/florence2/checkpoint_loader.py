from typing import ClassVar, override

from inference_engine import TorchDevicePlacement
from license_kit import LicenseExpression
from model_downloader import ModelCatalog, TransformersLocation
from transformers import Florence2ForConditionalGeneration, Florence2Processor

from ...settings import DetectorSettings
from ..transformers_checkpoint_loader import TransformersCheckpointLoader
from .detector import Florence2Detector
from .weights import FLORENCE2_WEIGHTS


class Florence2CheckpointLoader(TransformersCheckpointLoader[Florence2ForConditionalGeneration, Florence2Processor]):
    """
    Loads Florence-2.
    """

    WEIGHTS: ClassVar[ModelCatalog] = FLORENCE2_WEIGHTS

    @classmethod
    @override
    def load_parts(cls, location: TransformersLocation) -> tuple[Florence2ForConditionalGeneration, Florence2Processor]:
        model: Florence2ForConditionalGeneration = cls._load_model(location, (Florence2ForConditionalGeneration,))
        return model, Florence2Processor.from_pretrained(**location.keywords)

    @classmethod
    @override
    def _detector(
        cls,
        settings: DetectorSettings,
        license: LicenseExpression,
        placement: TorchDevicePlacement,
        model: Florence2ForConditionalGeneration,
        processor: Florence2Processor,
    ) -> Florence2Detector:
        placement.prepare_model(model)
        return Florence2Detector(
            settings=settings, license=license, processor=processor, model=model, placement=placement
        )
