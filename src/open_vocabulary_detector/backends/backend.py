from enum import StrEnum
from typing import TYPE_CHECKING

from ..prompt import PromptKind

if TYPE_CHECKING:
    from .checkpoint_loader import CheckpointLoader


class DetectorBackend(StrEnum):
    """
    Detector family.

    Model-specific values (weights, recommended thresholds) live in the YAML presets;
    only what code must know about a family, what loads it and the prompt kinds it accepts, is defined here.

    Attributes
    ----------
    GROUNDING_DINO : str
        Grounding DINO or MM-Grounding-DINO (also LLMDet weights) through Hugging Face ``transformers``;
        the checkpoint decides which.
    OWL_VIT : str
        OWL-ViT or OWLv2 through Hugging Face ``transformers``; the checkpoint decides which.
    OMDET_TURBO : str
        OmDet-Turbo through Hugging Face ``transformers``.
    FLORENCE2 : str
        Florence-2 open-vocabulary detection through Hugging Face ``transformers``.
    YOLO_WORLD : str
        YOLO-World through Ultralytics.
    YOLOE : str
        YOLOE (text and visual queries) through Ultralytics.
    """

    GROUNDING_DINO = "grounding_dino"
    OWL_VIT = "owl_vit"
    OMDET_TURBO = "omdet_turbo"
    FLORENCE2 = "florence2"
    YOLO_WORLD = "yolo_world"
    YOLOE = "yoloe"

    @property
    def checkpoint_loader(self) -> "type[CheckpointLoader]":
        """
        What loads the checkpoints of the backend, importing the sub-package of this backend only.

        Returns
        -------
        type[CheckpointLoader]
            Class building the detector of a checkpoint.

        Raises
        ------
        ModuleNotFoundError
            If the backend is ``YOLO_WORLD`` or ``YOLOE`` and Ultralytics is not installed.
        """
        match self:
            case DetectorBackend.GROUNDING_DINO:
                from .grounding_dino import GroundingDinoCheckpointLoader

                return GroundingDinoCheckpointLoader
            case DetectorBackend.OWL_VIT:
                from .owl_vit import OwlCheckpointLoader

                return OwlCheckpointLoader
            case DetectorBackend.OMDET_TURBO:
                from .omdet_turbo import OmDetTurboCheckpointLoader

                return OmDetTurboCheckpointLoader
            case DetectorBackend.FLORENCE2:
                from .florence2 import Florence2CheckpointLoader

                return Florence2CheckpointLoader
            case DetectorBackend.YOLO_WORLD | DetectorBackend.YOLOE:
                from .ultralytics import UltralyticsCheckpointLoader

                return UltralyticsCheckpointLoader

    @property
    def supported_prompt_kinds(self) -> frozenset[PromptKind]:
        """
        Query kinds the backend accepts; OWL-ViT and YOLOE also accept both kinds mixed in one prompt.

        Returns
        -------
        frozenset[PromptKind]
            ``TEXT`` for every backend, plus ``VISUAL`` for OWL-ViT and YOLOE.
        """
        match self:
            case DetectorBackend.OWL_VIT | DetectorBackend.YOLOE:
                return frozenset({PromptKind.TEXT, PromptKind.VISUAL})
            case (
                DetectorBackend.GROUNDING_DINO
                | DetectorBackend.OMDET_TURBO
                | DetectorBackend.FLORENCE2
                | DetectorBackend.YOLO_WORLD
            ):
                return frozenset({PromptKind.TEXT})
