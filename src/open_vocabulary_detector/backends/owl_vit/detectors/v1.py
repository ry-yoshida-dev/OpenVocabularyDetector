from typing import ClassVar

from model_loader.transformers import TransformersLoader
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
    def _load_processor(cls, loader: TransformersLoader) -> OwlViTProcessor | Owlv2Processor:
        return OwlViTProcessor.from_pretrained(**loader.keywords)

    @classmethod
    def _load_model(cls, loader: TransformersLoader) -> OwlViTForObjectDetection | Owlv2ForObjectDetection:
        return loader.load_model(OwlViTForObjectDetection)

    @staticmethod
    def _backbone(model: OwlViTForObjectDetection | Owlv2ForObjectDetection) -> OwlViTModel | Owlv2Model:
        if not isinstance(model, OwlViTForObjectDetection):
            raise TypeError(f"OwlViTDetector needs a OwlViTForObjectDetection. got {type(model).__name__}")
        return model.owlvit
