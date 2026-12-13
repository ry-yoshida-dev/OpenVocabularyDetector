from dataclasses import dataclass
from typing import ClassVar

from inference_engine import TorchGraphRuntime, TorchRuntime
from transformers import Owlv2Processor, OwlViTProcessor

from .image_encoder import OwlImageEncoder
from .text_encoder import OwlTextEncoder
from .towers import OwlTowers


@dataclass(frozen=True, eq=False)
class OwlTowerModules:
    """
    PyTorch modules of an OWL checkpoint, loaded in float32 on the CPU, before they are run or exported.

    Attributes
    ----------
    processor : OwlViTProcessor | Owlv2Processor
        Processor of the checkpoint.
    image_encoder : OwlImageEncoder
        Image side of the detection model.
    text_encoder : OwlTextEncoder
        Text tower of the backbone.
    text_token_limit : int
        Number of tokens the text tower reads, padding included.
    """

    IMAGE_INPUT_NAMES: ClassVar[tuple[str, ...]] = ("pixel_values",)
    TEXT_INPUT_NAMES: ClassVar[tuple[str, ...]] = ("input_ids", "attention_mask")

    processor: OwlViTProcessor | Owlv2Processor
    image_encoder: OwlImageEncoder
    text_encoder: OwlTextEncoder
    text_token_limit: int

    def to_towers(self, runtime: TorchRuntime) -> OwlTowers:
        """
        Run the modules with PyTorch, moving and casting them in place.

        Parameters
        ----------
        runtime : TorchRuntime
            Device and precision to run on.

        Returns
        -------
        OwlTowers
            Towers backed by ``TorchGraphRuntime``.
        """
        return OwlTowers(
            processor=self.processor,
            image_encoder=TorchGraphRuntime(
                self.image_encoder, runtime, self.IMAGE_INPUT_NAMES, OwlImageEncoder.OUTPUT_NAMES
            ),
            text_encoder=TorchGraphRuntime(
                self.text_encoder, runtime, self.TEXT_INPUT_NAMES, OwlTextEncoder.OUTPUT_NAMES
            ),
            text_token_limit=self.text_token_limit,
        )
