"""
Florence-2 checkpoints of Microsoft under the MIT license, as converted for ``transformers`` by ``florence-community``.

Training data: the images of FLD-5B, which the paper takes from ImageNet-22k, Objects365, Open Images, Conceptual
Captions and LAION; the ``-ft`` models were trained further on the supervised datasets of its Table 14, COCO among them.
Those ``license_kit`` knows the terms of are declared.

``generation_config.json`` is pinned too, since its options, such as ``no_repeat_ngram_size``, change the boxes.
Pinned to the commits read in December 2026, with the files ``from_pretrained`` reads; the digests are those of the Hub.
"""

from license_kit import DatasetTerms, License, WorkOrigin
from model_downloader import ModelCatalog, SnapshotFile, TransformersFile, TransformersWeightsFactory

_FLORENCE2: TransformersWeightsFactory = TransformersWeightsFactory(
    owner="florence-community",
    origin=WorkOrigin(
        authors="Bin Xiao et al., Microsoft",
        project_url="https://huggingface.co/microsoft/Florence-2-large",
        paper_url="https://arxiv.org/abs/2311.06242",
    ),
    weights_license=License.MIT,
)
_FLD_5B: tuple[DatasetTerms, ...] = (DatasetTerms.IMAGENET_21K, DatasetTerms.OBJECTS365)

_PROCESSOR_AND_GENERATION: tuple[SnapshotFile, ...] = (
    SnapshotFile(
        path=TransformersFile.IMAGE_PROCESSOR,
        sha256="1396ec5a0a7adfe1c04fb777b09e8ba753be6dbb5868212ab3c3ef39d91fe031",
        size_bytes=603,
    ),
    SnapshotFile(
        path=TransformersFile.TOKENIZER,
        sha256="3ad7001f773409abe6bba33eac92662611a73d72f459bda2f00d2a221dd31ce4",
        size_bytes=3748144,
    ),
    SnapshotFile(
        path=TransformersFile.TOKENIZER_CONFIG,
        sha256="cb5f80bd9afa767bb1bb798ee5f0a79eae45239b8e72506166b4218175a16723",
        size_bytes=197922,
    ),
    SnapshotFile(
        path=TransformersFile.GENERATION_CONFIG,
        sha256="0251459c49cc358ac033b5d4b8569e61ac22bde5d76be404b97a44cfb33fb12e",
        size_bytes=292,
    ),
)
_BASE_CONFIG: SnapshotFile = SnapshotFile(
    path=TransformersFile.CONFIG,
    sha256="2a4dfe9885d183da121f239ada734bd700ee6908b650a7a25ab32eb104fe1d7a",
    size_bytes=2387,
)


FLORENCE2_WEIGHTS: ModelCatalog = ModelCatalog(
    (
        _FLORENCE2.weights(
            "Florence-2-base",
            "00921df66db728a9ceb750f5eca43e5c203a2051",
            (
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="62f3e696da74f8869a68ddb529a9b3e14eb25b21c592cb3dea6179bf944df6a0",
                    size_bytes=463178864,
                ),
                _BASE_CONFIG,
                *_PROCESSOR_AND_GENERATION,
            ),
            _FLD_5B,
        ),
        _FLORENCE2.weights(
            "Florence-2-base-ft",
            "0b03b6f15a4a211370fb204aee4e7dd48887ea37",
            (
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="ab06dea66b16d5e54513256d64854be2194443452fd0d84353b40a278bf87d42",
                    size_bytes=463178864,
                ),
                _BASE_CONFIG,
                *_PROCESSOR_AND_GENERATION,
            ),
            (*_FLD_5B, DatasetTerms.COCO),
        ),
        _FLORENCE2.weights(
            "Florence-2-large",
            "4271c66b88cdbc05735372ec13b2360108de5317",
            (
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="7715423d6549bf1e71188bdd84f4ac960cc0597886af24a5ef7b66f128660685",
                    size_bytes=1553541016,
                ),
                SnapshotFile(
                    path=TransformersFile.CONFIG,
                    sha256="8412483f687f2f71587328a38c6fa70a68d9488f28e90607be3c182641f60f2c",
                    size_bytes=2396,
                ),
                *_PROCESSOR_AND_GENERATION,
            ),
            _FLD_5B,
        ),
        _FLORENCE2.weights(
            "Florence-2-large-ft",
            "26b734a54fdfbf9c398351eedfabb7f27fc470b7",
            (
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="58a76f4be257b0dd03ddd6b16c2bb05f4e1910c550047c8fbc4d85de638c619e",
                    size_bytes=1540958064,
                ),
                SnapshotFile(
                    path=TransformersFile.CONFIG,
                    sha256="4f6607fc3fd52dcba9fa6535abcd06c5182df4afd8e3de6f7055cc0d56a38ff7",
                    size_bytes=2396,
                ),
                *_PROCESSOR_AND_GENERATION,
            ),
            (*_FLD_5B, DatasetTerms.COCO),
        ),
    )
)
