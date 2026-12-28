import pytest

from open_vocabulary_detector.backends.grounding_dino import GroundingCaption


def test_caption_spans_point_to_text_queries() -> None:
    caption: GroundingCaption = GroundingCaption.from_queries(("Cat", "traffic cone"))
    assert caption.text == "cat . traffic cone ."
    assert [caption.text[start:end] for start, end in caption.query_spans] == ["cat", "traffic cone"]


@pytest.mark.parametrize("text_query", ["st. bernard", "what?"])
def test_caption_rejects_phrase_delimiters_inside_a_query(text_query: str) -> None:
    with pytest.raises(ValueError, match="must not contain"):
        GroundingCaption.from_queries(("cat", text_query))
