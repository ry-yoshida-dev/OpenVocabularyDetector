from typing import cast

from transformers import Florence2Processor


class TaskTextWriter:
    """
    Writes the text Florence-2 reads for a task, as its processor does when it is given the images too.

    The text starts with one placeholder token per image feature, which the model replaces by the features, so images
    are preprocessed once and shared by the texts of many tasks.
    """

    def __init__(self, processor: Florence2Processor) -> None:
        """
        Parameters
        ----------
        processor : Florence2Processor
            Processor of the checkpoint.

        Raises
        ------
        TypeError
            If the processor does not state its image token and their number.
        """
        image_token: object = cast(object, processor.image_token)
        image_token_count: object = cast(object, processor.num_image_tokens)
        if not isinstance(image_token, str) or not isinstance(image_token_count, int):
            raise TypeError(
                f"expected a str image token and an int token count. got {type(image_token)} "
                + f"and {type(image_token_count)}"
            )
        self._processor: Florence2Processor = processor
        self._image_token: str = image_token
        self._image_placeholder: str = image_token * image_token_count

    def write(self, task_token: str, task_input: str) -> str:
        """
        Write the text of one task.

        Parameters
        ----------
        task_token : str
            Task taking an input, e.g. ``"<OPEN_VOCABULARY_DETECTION>"``.
        task_input : str
            Phrase or location tokens the task is about.

        Raises
        ------
        ValueError
            If the input holds the image token, which would stand for one more image feature.

        Returns
        -------
        str
            Text to tokenize without adding special tokens.
        """
        if self._image_token in task_input:
            raise ValueError(f"the task input must not contain {self._image_token!r}. got {task_input!r}")
        text: str = (
            self._image_placeholder
            + self._processor.tokenizer.bos_token
            + self._processor.task_prompts_with_input[task_token].format(input=task_input)
            + self._processor.tokenizer.eos_token
        )
        return text
