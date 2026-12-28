from typing import ClassVar, override

from inference_engine import TorchDevicePlacement
from license_kit import LicenseExpression
from model_downloader import ModelCatalog, TransformersLocation
from transformers import GroundingDinoForObjectDetection, GroundingDinoProcessor, MMGroundingDinoForObjectDetection

from ...settings import DetectorSettings
from ..transformers_checkpoint_loader import TransformersCheckpointLoader
from .detector import GroundingDinoDetector
from .separate_box_heads import MMGroundingDinoWithSeparateBoxHeads
from .weights import GROUNDING_DINO_WEIGHTS


class GroundingDinoCheckpointLoader(
    TransformersCheckpointLoader[
        GroundingDinoForObjectDetection | MMGroundingDinoForObjectDetection, GroundingDinoProcessor
    ]
):
    """
    Loads Grounding DINO and MM-Grounding-DINO (also LLMDet), the latter as
    ``MMGroundingDinoWithSeparateBoxHeads`` so that the per-layer box heads of its checkpoints survive loading.
    """

    WEIGHTS: ClassVar[ModelCatalog] = GROUNDING_DINO_WEIGHTS
    MODEL_CLASSES: ClassVar[tuple[type[GroundingDinoForObjectDetection | MMGroundingDinoForObjectDetection], ...]] = (
        GroundingDinoForObjectDetection,
        MMGroundingDinoWithSeparateBoxHeads,
    )

    @classmethod
    @override
    def load_parts(
        cls, location: TransformersLocation
    ) -> tuple[GroundingDinoForObjectDetection | MMGroundingDinoForObjectDetection, GroundingDinoProcessor]:
        model: GroundingDinoForObjectDetection | MMGroundingDinoForObjectDetection = cls._load_model(
            location, cls.MODEL_CLASSES
        )
        return model, GroundingDinoProcessor.from_pretrained(**location.keywords)

    @classmethod
    @override
    def _detector(
        cls,
        settings: DetectorSettings,
        license: LicenseExpression,
        placement: TorchDevicePlacement,
        model: GroundingDinoForObjectDetection | MMGroundingDinoForObjectDetection,
        processor: GroundingDinoProcessor,
    ) -> GroundingDinoDetector:
        placement.prepare_model(model)
        return GroundingDinoDetector(
            settings=settings, license=license, processor=processor, model=model, placement=placement
        )
