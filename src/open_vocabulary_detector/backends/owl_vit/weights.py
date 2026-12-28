"""
OWL-ViT and OWLv2 checkpoints published by Google, whose project licenses the code and the checkpoints under Apache-2.0.

Training data: every model card names COCO and Open Images as examples of the detection datasets, though the OWL-ViT
paper says COCO was never trained on; COCO is declared, as the stricter reading. The OWL-ViT paper names Objects365 and
Visual Genome for these three models, and the OWLv2 paper WebLI and LVIS. The terms of Open Images, Visual Genome, WebLI,
LVIS and the image-text pairs of CLIP are not known to ``license_kit``.

Two OWL-ViT repositories hold no safetensors file, so their pickles are declared, which ``ModelDownloader`` scans.
Pinned to the commits read in December 2026, with the files ``from_pretrained`` reads; the digests are those of the Hub.
"""

from license_kit import DatasetTerms, License, WorkOrigin
from model_downloader import ModelCatalog, SnapshotFile, TransformersFile, TransformersWeightsFactory

_OWL_VIT: TransformersWeightsFactory = TransformersWeightsFactory(
    owner="google",
    origin=WorkOrigin(
        authors="Matthias Minderer et al., Google Research",
        project_url="https://github.com/google-research/scenic/tree/main/scenic/projects/owl_vit",
        paper_url="https://arxiv.org/abs/2205.06230",
    ),
    weights_license=License.APACHE_2_0,
)
_OWLV2: TransformersWeightsFactory = TransformersWeightsFactory(
    owner="google",
    origin=WorkOrigin(
        authors="Matthias Minderer, Alexey Gritsenko, Neil Houlsby, Google DeepMind",
        project_url="https://github.com/google-research/scenic/tree/main/scenic/projects/owl_vit",
        paper_url="https://arxiv.org/abs/2306.09683",
    ),
    weights_license=License.APACHE_2_0,
)
_OWL_VIT_DATASETS: tuple[DatasetTerms, ...] = (DatasetTerms.OBJECTS365, DatasetTerms.COCO)
_OWLV2_DATASETS: tuple[DatasetTerms, ...] = (DatasetTerms.COCO,)

_VOCABULARY: tuple[SnapshotFile, ...] = (
    SnapshotFile(
        path=TransformersFile.BPE_VOCABULARY,
        sha256="e089ad92ba36837a0d31433e555c8f45fe601ab5c221d4f607ded32d9f7a4349",
        size_bytes=1059962,
    ),
    SnapshotFile(
        path=TransformersFile.BPE_MERGES,
        sha256="9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a",
        size_bytes=524619,
    ),
)
_OWL_VIT_TOKENIZER_CONFIG: SnapshotFile = SnapshotFile(
    path=TransformersFile.TOKENIZER_CONFIG,
    sha256="da35aceebeda2adf44094a5867940b09379323b9390fa9197b57044e106bfb6e",
    size_bytes=775,
)
_OWL_VIT_BASE_IMAGE_PROCESSOR: SnapshotFile = SnapshotFile(
    path=TransformersFile.IMAGE_PROCESSOR,
    sha256="2010d320cd2c68a8bb1de69aaa8f89daf173ef17cc22a30e4baf44b2f0e9bb6e",
    size_bytes=392,
)
_OWLV2_TOKENIZER_CONFIG: SnapshotFile = SnapshotFile(
    path=TransformersFile.TOKENIZER_CONFIG,
    sha256="b55cda6198e152ded427c8a9b3faf1cccf27a7fa080697a62f6ff143f511f44f",
    size_bytes=1100,
)
_OWLV2_BASE_CONFIGS: tuple[SnapshotFile, ...] = (
    SnapshotFile(
        path=TransformersFile.CONFIG,
        sha256="ba9df8c25a4b8461887dd0a93d9252c9cd84697fe8d49a9d8794ce409af9acb2",
        size_bytes=414,
    ),
    SnapshotFile(
        path=TransformersFile.IMAGE_PROCESSOR,
        sha256="cf3e396635b797ee1a464e1b2836e98748f8edac19e89aaa2c93b55ac15b0064",
        size_bytes=425,
    ),
)
_OWLV2_LARGE_CONFIGS: tuple[SnapshotFile, ...] = (
    SnapshotFile(
        path=TransformersFile.CONFIG,
        sha256="3d45ac1f2698c5d824aef0a0dacd356d063f9cd950119103a03fd6a62b828a52",
        size_bytes=617,
    ),
    SnapshotFile(
        path=TransformersFile.IMAGE_PROCESSOR,
        sha256="15cfb3c68e48169abf0ff599a65123d79f92d6f2e3eff6f5ae96bb69e76359f6",
        size_bytes=427,
    ),
)


OWL_VIT_WEIGHTS: ModelCatalog = ModelCatalog(
    (
        _OWL_VIT.weights(
            "owlvit-base-patch32",
            "cbc355fb364588351c5d51c7f74465e8e7ec6f72",
            (
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="4dbe0399f0b7d7c8dddf1535a98769cc30743bebc877aea681998c8d984ce52b",
                    size_bytes=612983940,
                ),
                SnapshotFile(
                    path=TransformersFile.CONFIG,
                    sha256="b5934e0d2933194b8a85f93674e577feaa1a1ba2dc1d143b2d5e5305ff7a9d7c",
                    size_bytes=4418,
                ),
                _OWL_VIT_BASE_IMAGE_PROCESSOR,
                _OWL_VIT_TOKENIZER_CONFIG,
                *_VOCABULARY,
            ),
            _OWL_VIT_DATASETS,
        ),
        _OWL_VIT.weights(
            "owlvit-base-patch16",
            "4b420debb9c806fc4caf9ecc8efb72208c0db892",
            (
                SnapshotFile(
                    path=TransformersFile.PICKLED_WEIGHTS,
                    sha256="de5c19e5c16a57507e7e3f979e59b4e9ea80e3e1804835f37c07748534f40222",
                    size_bytes=611293509,
                ),
                SnapshotFile(
                    path=TransformersFile.CONFIG,
                    sha256="540ba38d22918b72dabaed452bfa2e91b6e27564e710849e97b9557f82232d6c",
                    size_bytes=4418,
                ),
                _OWL_VIT_BASE_IMAGE_PROCESSOR,
                _OWL_VIT_TOKENIZER_CONFIG,
                *_VOCABULARY,
            ),
            _OWL_VIT_DATASETS,
        ),
        _OWL_VIT.weights(
            "owlvit-large-patch14",
            "faf39bb4c1f3ff75544daacd5fd327e9101ecff7",
            (
                SnapshotFile(
                    path=TransformersFile.PICKLED_WEIGHTS,
                    sha256="9be842266b5eae392bd07454c249c0213bfd3fc2fe8b8748cc5a5bea9a273c07",
                    size_bytes=1735754597,
                ),
                SnapshotFile(
                    path=TransformersFile.CONFIG,
                    sha256="9a32246cb3be571436f7efb259fee76cea032dcc674fa105b11a3f4faafbfb82",
                    size_bytes=4421,
                ),
                SnapshotFile(
                    path=TransformersFile.IMAGE_PROCESSOR,
                    sha256="0f4cf07940ed1eccd279e48803aada9d8c5dacb5cd3fee546a955e89c08f3909",
                    size_bytes=392,
                ),
                _OWL_VIT_TOKENIZER_CONFIG,
                *_VOCABULARY,
            ),
            _OWL_VIT_DATASETS,
        ),
        _OWLV2.weights(
            "owlv2-base-patch16",
            "2a1560802f8cf3c408fec9b809d705f56a2f7146",
            (
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="c4a566429e6b2c015abacb53087bf673260486c369a84e626e9b09fe57ca316d",
                    size_bytes=619918824,
                ),
                *_OWLV2_BASE_CONFIGS,
                _OWLV2_TOKENIZER_CONFIG,
                *_VOCABULARY,
            ),
            _OWLV2_DATASETS,
        ),
        _OWLV2.weights(
            "owlv2-base-patch16-ensemble",
            "cfd3195ba4ea9592eec887ded089f4c08eff231d",
            (
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="e1e130b9e404cf91a75ad45644c1da9d7fa5284085eecc864266a6923efb99e7",
                    size_bytes=619918824,
                ),
                *_OWLV2_BASE_CONFIGS,
                _OWLV2_TOKENIZER_CONFIG,
                *_VOCABULARY,
            ),
            _OWLV2_DATASETS,
        ),
        _OWLV2.weights(
            "owlv2-large-patch14",
            "1aabc4ed23010cbcce9b6906e57392fe13622038",
            (
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="f66eaab5fb380c243afe6d7292f8095107809a02acdd9128191b103dc291ea57",
                    size_bytes=1750520144,
                ),
                *_OWLV2_LARGE_CONFIGS,
                _OWLV2_TOKENIZER_CONFIG,
                *_VOCABULARY,
            ),
            _OWLV2_DATASETS,
        ),
        _OWLV2.weights(
            "owlv2-large-patch14-ensemble",
            "95e26936e865f87db1742128404b3c035d47d89d",
            (
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="d1c2261503c55aaf400667a843a54a5167e3c696334674c4093d6d10f7f40075",
                    size_bytes=1750520144,
                ),
                *_OWLV2_LARGE_CONFIGS,
                _OWLV2_TOKENIZER_CONFIG,
                *_VOCABULARY,
            ),
            _OWLV2_DATASETS,
        ),
    )
)
