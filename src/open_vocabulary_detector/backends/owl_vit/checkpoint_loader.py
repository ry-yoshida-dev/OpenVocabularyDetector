from typing import ClassVar, override

from inference_engine import TorchDevicePlacement, TorchModelRuntime
from license_kit import LicenseExpression
from model_downloader import ModelCatalog, TransformersLocation
from transformers import Owlv2ForObjectDetection, Owlv2Processor, OwlViTForObjectDetection, OwlViTProcessor

from ...settings import DetectorSettings
from ..transformers_checkpoint_loader import TransformersCheckpointLoader
from .detector import OwlDetector
from .image_encoder import OwlImageEncoder
from .text_encoder import OwlTextEncoder
from .weights import OWL_VIT_WEIGHTS


class OwlCheckpointLoader(
    TransformersCheckpointLoader[OwlViTForObjectDetection | Owlv2ForObjectDetection, OwlViTProcessor | Owlv2Processor]
):
    """
    Loads OWL-ViT and OWLv2, each with the processor of its version.
    """

    WEIGHTS: ClassVar[ModelCatalog] = OWL_VIT_WEIGHTS
    MODEL_CLASSES: ClassVar[tuple[type[OwlViTForObjectDetection | Owlv2ForObjectDetection], ...]] = (
        OwlViTForObjectDetection,
        Owlv2ForObjectDetection,
    )

    @classmethod
    @override
    def load_parts(
        cls, location: TransformersLocation
    ) -> tuple[OwlViTForObjectDetection | Owlv2ForObjectDetection, OwlViTProcessor | Owlv2Processor]:
        model: OwlViTForObjectDetection | Owlv2ForObjectDetection = cls._load_model(location, cls.MODEL_CLASSES)
        processor_class: type[OwlViTProcessor | Owlv2Processor] = (
            OwlViTProcessor if isinstance(model, OwlViTForObjectDetection) else Owlv2Processor
        )
        return model, processor_class.from_pretrained(**location.keywords)

    @classmethod
    @override
    def _detector(
        cls,
        settings: DetectorSettings,
        license: LicenseExpression,
        placement: TorchDevicePlacement,
        model: OwlViTForObjectDetection | Owlv2ForObjectDetection,
        processor: OwlViTProcessor | Owlv2Processor,
    ) -> OwlDetector:
        text_encoder: OwlTextEncoder = OwlTextEncoder(model)
        return OwlDetector(
            settings=settings,
            license=license,
            processor=processor,
            image_encoder=TorchModelRuntime(
                OwlImageEncoder(model), placement, OwlImageEncoder.INPUT_NAMES, OwlImageEncoder.OUTPUT_NAMES
            ),
            text_encoder=TorchModelRuntime(
                text_encoder, placement, OwlTextEncoder.INPUT_NAMES, OwlTextEncoder.OUTPUT_NAMES
            ),
            text_token_limit=text_encoder.token_limit,
        )
