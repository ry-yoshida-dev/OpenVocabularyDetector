from model_loader.transformers import TransformersLoader

from ..detector import GroundingDetector
from ..separate_box_heads import MMGroundingDinoWithSeparateBoxHeads


class MMGroundingDinoDetector(GroundingDetector[MMGroundingDinoWithSeparateBoxHeads]):
    """
    MM-Grounding-DINO detector backed by ``transformers.MMGroundingDinoForObjectDetection``.

    LLMDet checkpoints share the architecture and load through this detector as well. The model is loaded as
    ``MMGroundingDinoWithSeparateBoxHeads`` so that the per-layer box heads of the checkpoints survive loading.
    """

    def _load_model(self, loader: TransformersLoader) -> MMGroundingDinoWithSeparateBoxHeads:
        return loader.load_model(MMGroundingDinoWithSeparateBoxHeads)
