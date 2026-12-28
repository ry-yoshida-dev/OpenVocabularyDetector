"""
The OmDet-Turbo checkpoint published by its authors under Apache-2.0, the license of the project.

The paper names Objects365 and GoldG as its training data; the terms of GoldG are not known to ``license_kit``.

Pinned to the commit read in December 2026, with the files ``from_pretrained`` reads; the digests are those of the Hub.
"""

from license_kit import DatasetTerms, License, WorkOrigin
from model_downloader import ModelCatalog, SnapshotFile, TransformersFile, TransformersWeightsFactory

_OM_AI_LAB: TransformersWeightsFactory = TransformersWeightsFactory(
    owner="omlab",
    origin=WorkOrigin(
        authors="Tiancheng Zhao et al., Om AI Lab",
        project_url="https://github.com/om-ai-lab/OmDet",
        paper_url="https://arxiv.org/abs/2403.06892",
    ),
    weights_license=License.APACHE_2_0,
)

OMDET_TURBO_WEIGHTS: ModelCatalog = ModelCatalog(
    (
        _OM_AI_LAB.weights(
            "omdet-turbo-swin-tiny-hf",
            "0baefcd002897ce30b1f5e840591fe0e7b99d3fb",
            (
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="439d1575d7e237ad565ed6969ea2a2dfcedf2086155e9ca3ac96cd6180a48cfd",
                    size_bytes=461822656,
                ),
                SnapshotFile(
                    path=TransformersFile.CONFIG,
                    sha256="c0d6546428c6dd7e72d9c8e2123cdd7ff24925dfbff9b535b66cd2f19ca65c46",
                    size_bytes=1959,
                ),
                SnapshotFile(
                    path=TransformersFile.IMAGE_PROCESSOR,
                    sha256="cc6c8ac92ba1a8a62065f3439ebb58f01e4895fa038901e1df14c3427a617e23",
                    size_bytes=492,
                ),
                SnapshotFile(
                    path=TransformersFile.TOKENIZER_CONFIG,
                    sha256="e27c4dfb5e3f95e39968080f024ad7fd8f11709acfd0b9ae669285bbedc5fad3",
                    size_bytes=749,
                ),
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
            ),
            (DatasetTerms.OBJECTS365,),
        ),
    )
)
