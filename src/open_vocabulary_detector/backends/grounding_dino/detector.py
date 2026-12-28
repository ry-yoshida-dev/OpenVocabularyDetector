import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import ClassVar, override

import torch
from image_tools import ImageSize
from inference_engine import TorchDevicePlacement
from PIL import Image
from transformers import (
    BatchEncoding,
    GroundingDinoForObjectDetection,
    GroundingDinoProcessor,
    MMGroundingDinoForObjectDetection,
)

from ...detector import OpenVocabularyDetector
from ...prompt import Prompt
from ...results import DetectionResult
from ..backend import DetectorBackend
from .caption import GroundingCaption
from .tokenized_caption import TokenizedCaption


@dataclass(eq=False, kw_only=True)
class GroundingDinoDetector(OpenVocabularyDetector):
    """
    Grounding DINO and MM-Grounding-DINO (also LLMDet) detector backed by Hugging Face ``transformers``.

    Text queries are joined into a caption (``"car . suv . taxi . dog ."``). Each predicted box is assigned the
    query whose tokens have the highest probability, so queries and their classes map back to the prompt without
    phrase matching. The tokenized caption is reused while the same queries are detected, and must fit in the model's
    ``max_text_len`` tokens. Text features cannot be cached per query, because Grounding DINO fuses text and image
    early.

    The images of a mini-batch are padded to a common size, whose masked padding still moves scores by a few hundredths.

    Attributes
    ----------
    processor : GroundingDinoProcessor
        Processor of the checkpoint.
    model : GroundingDinoForObjectDetection | MMGroundingDinoForObjectDetection
        Model of the checkpoint, prepared by ``placement``.
    placement : TorchDevicePlacement
        Device and precision of the model.
    """

    BACKEND: ClassVar[DetectorBackend] = DetectorBackend.GROUNDING_DINO
    FINEST_FEATURE_STRIDE: ClassVar[int] = 8

    processor: GroundingDinoProcessor
    model: GroundingDinoForObjectDetection | MMGroundingDinoForObjectDetection
    placement: TorchDevicePlacement
    _tokenized_caption: TokenizedCaption | None = field(default=None, init=False, repr=False)

    def _caption_of(self, prompt: Prompt) -> TokenizedCaption:
        caption: GroundingCaption = GroundingCaption.from_queries(prompt.query_texts)
        if self._tokenized_caption is None or self._tokenized_caption.caption != caption:
            self._tokenized_caption = self._tokenize(caption)
        return self._tokenized_caption

    def _tokenize(self, caption: GroundingCaption) -> TokenizedCaption:
        encoding: BatchEncoding = self.processor.tokenizer(
            caption.text, return_offsets_mapping=True, return_tensors="pt"
        )
        tokenized_caption: TokenizedCaption = TokenizedCaption.from_encoding(
            caption, encoding.to(self.placement.device)
        )
        max_text_length: int = self.model.config.max_text_len
        if tokenized_caption.token_count > max_text_length:
            raise ValueError(
                f"caption has {tokenized_caption.token_count} tokens, exceeding the limit of {max_text_length}. "
                + "split the queries into several prompts."
            )
        return tokenized_caption

    def _pad_narrow_images(
        self, pixel_values: torch.Tensor, pixel_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Pad a mini-batch of very elongated images, whose feature maps hold fewer positions than the model picks.

        Parameters
        ----------
        pixel_values : torch.Tensor
            Processed images, shape (B, 3, H, W).
        pixel_mask : torch.Tensor
            1 for pixels of the image and 0 for padding, shape (B, H, W).

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            The inputs, padded with masked pixels at the bottom and right when they are too small.
        """
        height, width = pixel_mask.shape[-2:]
        query_count: int = self.model.config.num_queries
        if (height // self.FINEST_FEATURE_STRIDE) * (width // self.FINEST_FEATURE_STRIDE) >= query_count:
            return pixel_values, pixel_mask
        side: int = math.ceil(math.sqrt(query_count)) * self.FINEST_FEATURE_STRIDE
        padding: tuple[int, int, int, int] = (0, max(side - width, 0), 0, max(side - height, 0))
        return torch.nn.functional.pad(pixel_values, padding), torch.nn.functional.pad(pixel_mask, padding)

    @override
    def _detect_mini_batch(self, images: Sequence[Image.Image], prompt: Prompt) -> list[DetectionResult]:
        tokenized_caption: TokenizedCaption = self._caption_of(prompt)
        image_inputs: BatchEncoding = self.processor.image_processor(images=list(images), return_tensors="pt")
        pixel_values, pixel_mask = self._pad_narrow_images(image_inputs["pixel_values"], image_inputs["pixel_mask"])
        batch_size: int = len(images)
        with torch.inference_mode():
            outputs = self.model(
                pixel_values=self.placement.to_model_input(pixel_values),
                pixel_mask=self.placement.to_device(pixel_mask),
                input_ids=tokenized_caption.input_ids.expand(batch_size, -1),
                attention_mask=tokenized_caption.attention_mask.expand(batch_size, -1),
                token_type_ids=tokenized_caption.token_type_ids.expand(batch_size, -1),
            )
        return self._postprocess(
            query_probabilities=tokenized_caption.query_probabilities(outputs.logits),
            normalized_cxcywh=outputs.pred_boxes,
            prompt=prompt,
            image_sizes=[ImageSize.from_image(image) for image in images],
        )
