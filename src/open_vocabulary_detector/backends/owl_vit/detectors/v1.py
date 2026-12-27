from typing import ClassVar

from transformers import (
    Owlv2ForObjectDetection,
    Owlv2Model,
    Owlv2Processor,
    OwlViTForObjectDetection,
    OwlViTModel,
    OwlViTProcessor,
)

from ..detector import OwlDetector
from ..image_fitting import ImageFitting


class OwlViTDetector(OwlDetector):
    """
    OWL-ViT (v1) detector backed by ``transformers.OwlViTForObjectDetection``.

    Images are resized to the square model input without padding, so boxes relative to the input are relative to
    the image as well.
    """

    IMAGE_FITTING: ClassVar[ImageFitting] = ImageFitting.STRETCH

    @classmethod
    def _load_processor(cls, weights_path: str) -> OwlViTProcessor | Owlv2Processor:
        return OwlViTProcessor.from_pretrained(weights_path)

    @classmethod
    def _load_model(cls, weights_path: str) -> OwlViTForObjectDetection | Owlv2ForObjectDetection:
        return OwlViTForObjectDetection.from_pretrained(weights_path)

    @staticmethod
    def _backbone(model: OwlViTForObjectDetection | Owlv2ForObjectDetection) -> OwlViTModel | Owlv2Model:
        if not isinstance(model, OwlViTForObjectDetection):
            raise TypeError(f"OwlViTDetector needs a OwlViTForObjectDetection. got {type(model).__name__}")
        return model.owlvit
