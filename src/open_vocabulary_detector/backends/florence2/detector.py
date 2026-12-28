from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import ClassVar, cast, override

import numpy as np
import torch
from array_type import Float64Array, Int64Array
from image_tools import ImageSize
from inference_engine import TorchDevicePlacement
from PIL import Image
from transformers import (
    BartConfig,
    BatchEncoding,
    BatchFeature,
    Florence2ForConditionalGeneration,
    Florence2Processor,
)
from transformers.modeling_outputs import BaseModelOutput, BaseModelOutputWithPooling

from ...detector import OpenVocabularyDetector
from ...prompt import Prompt
from ...results import DetectionResult
from ..backend import DetectorBackend
from .location_parser import LocationParser
from .task_text_writer import TaskTextWriter
from .token_generator import TokenGenerator


@dataclass(eq=False, kw_only=True)
class Florence2Detector(OpenVocabularyDetector):
    """
    Florence-2 detector backed by ``transformers.Florence2ForConditionalGeneration``.

    Florence-2 is generative: for the ``<OPEN_VOCABULARY_DETECTION>`` task it writes the boxes of one phrase as
    location tokens. Every text query is therefore generated separately over the mini-batch, and its boxes are
    assigned to that query, so no phrase matching is needed. Images are encoded once per mini-batch and shared
    by every query; each query is tokenized like the processor does, with the image placeholder tokens the model
    replaces by image features. The model gives no score, so every box has the
    confidence ``DETECTION_CONFIDENCE``; the confidence threshold keeps every box and NMS keeps the first of equally
    confident overlapping boxes, in query order. A phrase absent from the image usually still gets a box.

    Each text query is a separate beam search of ``BEAM_COUNT`` beams and up to ``MAX_NEW_TOKENS`` tokens, so
    inference time grows linearly with the number of queries. Keep prompts short, or prefer a detector that scores
    every query in one pass when a prompt has many queries.

    Attributes
    ----------
    processor : Florence2Processor
        Processor of the checkpoint.
    model : Florence2ForConditionalGeneration
        Model of the checkpoint, prepared by ``placement``.
    placement : TorchDevicePlacement
        Device and precision of the model.
    """

    BACKEND: ClassVar[DetectorBackend] = DetectorBackend.FLORENCE2
    TASK_TOKEN: ClassVar[str] = "<OPEN_VOCABULARY_DETECTION>"
    DETECTION_CONFIDENCE: ClassVar[float] = 1.0
    MAX_NEW_TOKENS: ClassVar[int] = 1024
    BEAM_COUNT: ClassVar[int] = 3

    processor: Florence2Processor
    model: Florence2ForConditionalGeneration
    placement: TorchDevicePlacement
    _task_text_writer: TaskTextWriter = field(init=False, repr=False)

    @override
    def __post_init__(self) -> None:
        super().__post_init__()
        self._task_text_writer = TaskTextWriter(self.processor)

    @override
    def _detect_mini_batch(self, images: Sequence[Image.Image], prompt: Prompt) -> list[DetectionResult]:
        # Tokenized first, so that a query that is too long is refused before the images are encoded.
        query_input_ids: list[torch.Tensor] = [self._tokenize_query(query_text) for query_text in prompt.query_texts]
        image_inputs: BatchFeature = self.processor.image_processor(images=list(images), return_tensors="pt")
        pixel_values: torch.Tensor = self.placement.to_model_input(image_inputs["pixel_values"])
        image_features: torch.Tensor = self._encode_images(pixel_values)
        image_boxes: list[list[Float64Array]] = [[] for _ in images]
        image_query_ids: list[list[Int64Array]] = [[] for _ in images]
        for query_id, input_ids in enumerate(query_input_ids):
            for image_index, normalized_xyxy in enumerate(self._generate_boxes(image_features, input_ids)):
                image_boxes[image_index].append(normalized_xyxy)
                image_query_ids[image_index].append(np.full(len(normalized_xyxy), query_id, dtype=np.int64))
        return [
            self._build_result(
                normalized_xyxy=np.concatenate(boxes),
                query_ids=np.concatenate(query_ids),
                prompt=prompt,
                image_size=ImageSize.from_image(image),
            )
            for boxes, query_ids, image in zip(image_boxes, image_query_ids, images, strict=True)
        ]

    def _generate_boxes(self, image_features: torch.Tensor, query_input_ids: torch.Tensor) -> list[Float64Array]:
        input_ids: torch.Tensor = query_input_ids.repeat(image_features.shape[0], 1)
        attention_mask: torch.Tensor = torch.ones_like(input_ids)
        with torch.inference_mode():
            generated_ids: torch.Tensor = cast(TokenGenerator, self.model).generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                encoder_outputs=self._encode_query(input_ids, attention_mask, image_features),
                max_new_tokens=self.MAX_NEW_TOKENS,
                num_beams=self.BEAM_COUNT,
                do_sample=False,
            )
        generated_texts: list[str] = self.processor.tokenizer.batch_decode(generated_ids, skip_special_tokens=False)
        return [LocationParser.parse(generated_text) for generated_text in generated_texts]

    def _encode_images(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """
        Encode images into the features that replace the image placeholders of every query.

        Parameters
        ----------
        pixel_values : torch.Tensor
            Preprocessed images, shape (B, C, H, W).

        Raises
        ------
        TypeError
            If the model returns no projected features.

        Returns
        -------
        torch.Tensor
            Projected features of each image, shape (B, F, D).
        """
        with torch.inference_mode():
            outputs: object = cast(object, self.model.get_image_features(pixel_values))
        if not isinstance(outputs, BaseModelOutputWithPooling) or outputs.pooler_output is None:
            raise TypeError(f"unexpected image encoder output: {type(outputs)}")
        return outputs.pooler_output

    def _encode_query(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor, image_features: torch.Tensor
    ) -> BaseModelOutput:
        """
        Encode a query with image features already computed, as ``generate`` does with pixels.

        Parameters
        ----------
        input_ids : torch.Tensor
            Token ids with image placeholders, shape (B, T).
        attention_mask : torch.Tensor
            Attention mask, shape (B, T).
        image_features : torch.Tensor
            Projected features of each image, shape (B, F, D).

        Raises
        ------
        TypeError
            If the language encoder returns another type.

        Returns
        -------
        BaseModelOutput
            Output of the language encoder.
        """
        embeddings: torch.Tensor = self.model.get_input_embeddings()(input_ids)
        features: torch.Tensor = image_features.to(embeddings.dtype)
        is_placeholder: torch.Tensor = self.model.get_placeholder_mask(
            cast(torch.LongTensor, input_ids), inputs_embeds=embeddings, image_features=features
        )
        language_encoder: torch.nn.Module = cast(torch.nn.Module, self.model.get_encoder())
        encoded: object = cast(
            object,
            language_encoder(
                inputs_embeds=embeddings.masked_scatter(is_placeholder, features), attention_mask=attention_mask
            ),
        )
        if not isinstance(encoded, BaseModelOutput):
            raise TypeError(f"unexpected language encoder output: {type(encoded)}")
        return encoded

    def _tokenize_query(self, query_text: str) -> torch.Tensor:
        prompt_text: str = self._task_text_writer.write(self.TASK_TOKEN, query_text)
        encoding: BatchEncoding = self.processor.tokenizer(prompt_text, add_special_tokens=False, return_tensors="pt")
        input_ids: torch.Tensor = encoding["input_ids"]
        text_config: object = cast(object, self.model.config.text_config)
        if not isinstance(text_config, BartConfig):
            raise TypeError(f"expected a BART language model. got {type(text_config)}")
        token_limit: int = text_config.max_position_embeddings
        if input_ids.shape[1] > token_limit:
            raise ValueError(
                f"a query and the image placeholders must fit in {token_limit} tokens. "
                + f"got {input_ids.shape[1]} tokens for {query_text!r}"
            )
        return self.placement.to_device(input_ids)

    def _build_result(
        self,
        normalized_xyxy: Float64Array,
        query_ids: Int64Array,
        prompt: Prompt,
        image_size: ImageSize,
    ) -> DetectionResult:
        scale: Float64Array = np.array(
            [image_size.width, image_size.height, image_size.width, image_size.height], dtype=np.float64
        )
        return self._suppress_and_sort(
            DetectionResult.from_xyxy(
                xyxy=normalized_xyxy * scale,
                confidences=np.full(len(query_ids), self.DETECTION_CONFIDENCE, dtype=np.float64),
                query_ids=query_ids,
                prompt=prompt,
                image_size=image_size,
            )
        )
