from types import SimpleNamespace
from typing import cast

import pytest
from transformers import Florence2Processor

from open_vocabulary_detector.backends.florence2 import TaskTextWriter


def build_processor(image_token: object = "<image>") -> Florence2Processor:
    return cast(
        Florence2Processor,
        SimpleNamespace(
            image_token=image_token,
            num_image_tokens=2,
            tokenizer=SimpleNamespace(bos_token="<s>", eos_token="</s>"),
            task_prompts_with_input={"<FIND>": "Locate {input} in the image."},
        ),
    )


def test_text_starts_with_the_image_tokens_and_holds_the_input() -> None:
    assert (
        TaskTextWriter(build_processor()).write("<FIND>", "a cat") == "<image><image><s>Locate a cat in the image.</s>"
    )


def test_processor_without_a_text_image_token_is_rejected() -> None:
    with pytest.raises(TypeError, match="str image token"):
        TaskTextWriter(build_processor(image_token=None))
