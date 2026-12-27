from collections.abc import Sequence
from typing import ClassVar, cast

import numpy as np
import torch
from array_type import Float64Array, Int64Array
from image_size import ImageSize
from inference_engine import TorchRuntime
from model_loader.transformers import TransformersLoader
from PIL import Image
from transformers import BatchEncoding, BatchFeature, Florence2ForConditionalGeneration, Florence2Processor

from ...detector import OpenVocabularyDetector
from ...options import DetectorBackend
from ...prompt import Prompt
from ...result import DetectionResult
from ...settings import DetectorSettings
from .location_parser import LocationParser
from .task_text import TaskText
from .token_generator import TokenGenerator


class Florence2Detector(OpenVocabularyDetector):
    """
    Florence-2 detector backed by ``transformers.Florence2ForConditionalGeneration``.

    Florence-2 is generative: for the ``<OPEN_VOCABULARY_DETECTION>`` task it writes the boxes of one phrase as
    location tokens. Every text query is therefore generated separately over the mini-batch, and its boxes are
    assigned to that query, so no phrase matching is needed. Images are preprocessed once per mini-batch and shared
    by every query; each query is tokenized like the processor does, with the image placeholder tokens the model
    replaces by image features. The model gives no score, so every box has the
    confidence ``DETECTION_CONFIDENCE``; the confidence threshold keeps every box and NMS keeps the first of equally
    confident overlapping boxes, in query order. A phrase absent from the image usually still gets a box.

    Each text query is a separate beam search of ``BEAM_COUNT`` beams and up to ``MAX_NEW_TOKENS`` tokens, so
    inference time grows linearly with the number of queries. Keep prompts short, or prefer a detector that scores
    every query in one pass when a prompt has many queries.
    """

    BACKEND: ClassVar[DetectorBackend] = DetectorBackend.FLORENCE2
    TASK_TOKEN: ClassVar[str] = "<OPEN_VOCABULARY_DETECTION>"
    DETECTION_CONFIDENCE: ClassVar[float] = 1.0
    MAX_NEW_TOKENS: ClassVar[int] = 1024
    BEAM_COUNT: ClassVar[int] = 3

    def __init__(self, settings: DetectorSettings) -> None:
        """
        Load the processor and model.

        Parameters
        ----------
        settings : DetectorSettings
            Florence-2 checkpoint, batching, device and thresholds.
        """
        super().__init__(settings)
        self._runtime: TorchRuntime = TorchRuntime(settings.execution.device, settings.execution.precision)
        loader: TransformersLoader = settings.checkpoint_loader()
        self._processor: Florence2Processor = Florence2Processor.from_pretrained(**loader.keywords)
        self._model: Florence2ForConditionalGeneration = loader.load_model(Florence2ForConditionalGeneration)
        self._runtime.prepare_model(self._model)
        self._task_text: TaskText = TaskText(self._processor)

    def _detect_mini_batch(self, images: Sequence[Image.Image], prompt: Prompt) -> list[DetectionResult]:
        image_inputs: BatchFeature = self._processor.image_processor(images=list(images), return_tensors="pt")
        pixel_values: torch.Tensor = self._runtime.to_model_input(image_inputs["pixel_values"])
        image_boxes: list[list[Float64Array]] = [[] for _ in images]
        image_query_ids: list[list[Int64Array]] = [[] for _ in images]
        for query_id, query_text in enumerate(prompt.query_texts):
            for image_index, normalized_xyxy in enumerate(self._generate_boxes(pixel_values, query_text)):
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

    def _generate_boxes(self, pixel_values: torch.Tensor, query_text: str) -> list[Float64Array]:
        input_ids: torch.Tensor = self._tokenize_query(query_text).repeat(pixel_values.shape[0], 1)
        with torch.inference_mode():
            generated_ids: torch.Tensor = cast(TokenGenerator, self._model).generate(
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                pixel_values=pixel_values,
                max_new_tokens=self.MAX_NEW_TOKENS,
                num_beams=self.BEAM_COUNT,
                do_sample=False,
            )
        generated_texts: list[str] = self._processor.tokenizer.batch_decode(generated_ids, skip_special_tokens=False)
        return [LocationParser.parse(generated_text) for generated_text in generated_texts]

    def _tokenize_query(self, query_text: str) -> torch.Tensor:
        prompt_text: str = self._task_text.write(self.TASK_TOKEN, query_text.strip())
        encoding: BatchEncoding = self._processor.tokenizer(prompt_text, add_special_tokens=False, return_tensors="pt")
        input_ids: torch.Tensor = encoding["input_ids"]
        return self._runtime.to_device(input_ids)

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
        result: DetectionResult = DetectionResult.from_xyxy(
            xyxy=normalized_xyxy * scale,
            confidences=np.full(len(query_ids), self.DETECTION_CONFIDENCE, dtype=np.float64),
            query_ids=query_ids,
            prompt=prompt,
            image_size=image_size,
        )
        return self._suppress_and_sort(result.filter_by_confidence(self.thresholds.confidence_threshold))
