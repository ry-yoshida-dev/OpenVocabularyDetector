from dataclasses import dataclass

from inference_engine import ModelRuntime
from transformers import Owlv2Processor, OwlViTProcessor


@dataclass(frozen=True, eq=False)
class OwlTowers:
    """
    Processor and graphs an OWL detector runs, whichever runtime runs the graphs.

    Attributes
    ----------
    processor : OwlViTProcessor | Owlv2Processor
        Processor of the checkpoint.
    image_encoder : ModelRuntime
        ``pixel_values`` to the outputs of ``OwlImageEncoder``.
    text_encoder : ModelRuntime
        ``input_ids`` and ``attention_mask`` to the output of ``OwlTextEncoder``.
    text_token_limit : int
        Number of tokens the text graph reads, padding included.

    Raises
    ------
    ValueError
        If ``text_token_limit`` is not positive.
    """

    processor: OwlViTProcessor | Owlv2Processor
    image_encoder: ModelRuntime
    text_encoder: ModelRuntime
    text_token_limit: int

    def __post_init__(self) -> None:
        if self.text_token_limit <= 0:
            raise ValueError(f"text_token_limit must be positive. got {self.text_token_limit}")
