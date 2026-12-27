from model_loader.transformers import TransformersLoader
from transformers import GroundingDinoForObjectDetection

from ..detector import GroundingDetector


class GroundingDinoDetector(GroundingDetector[GroundingDinoForObjectDetection]):
    """
    Grounding DINO detector backed by ``transformers.GroundingDinoForObjectDetection``.
    """

    def _load_model(self, loader: TransformersLoader) -> GroundingDinoForObjectDetection:
        return loader.load_model(GroundingDinoForObjectDetection)
