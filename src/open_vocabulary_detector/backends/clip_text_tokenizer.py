from collections.abc import Sequence
from dataclasses import dataclass

from transformers import BatchEncoding, PreTrainedTokenizerBase, TensorType


@dataclass(frozen=True, eq=False)
class ClipTextTokenizer:
    """
    Tokenizes the text queries of a CLIP text encoder, each padded to the number of tokens the encoder reads.

    Attributes
    ----------
    tokenizer : PreTrainedTokenizerBase
        Tokenizer of the checkpoint.
    token_limit : int
        Number of tokens the text encoder reads, padding included.
    """

    tokenizer: PreTrainedTokenizerBase
    token_limit: int

    def tokenize(self, text_queries: Sequence[str], tensor_type: TensorType) -> BatchEncoding:
        """
        Tokenize text queries, refusing one that would be cut off.

        Parameters
        ----------
        text_queries : Sequence[str]
            Text queries.
        tensor_type : TensorType
            Kind of the returned arrays.

        Raises
        ------
        ValueError
            If a query has more tokens than the text encoder reads.

        Returns
        -------
        BatchEncoding
            ``input_ids`` and ``attention_mask``, shape (Q, ``token_limit``) each.
        """
        encoding: BatchEncoding = self.tokenizer(list(text_queries), padding="max_length", max_length=self.token_limit)
        # Checked before the conversion, as rows of different lengths make no array.
        for text_query, token_ids in zip(text_queries, encoding["input_ids"], strict=True):
            if len(token_ids) > self.token_limit:
                raise ValueError(
                    f"text queries must fit in {self.token_limit} tokens. got {len(token_ids)} tokens for {text_query!r}"
                )
        encoding.convert_to_tensors(tensor_type)
        return encoding
