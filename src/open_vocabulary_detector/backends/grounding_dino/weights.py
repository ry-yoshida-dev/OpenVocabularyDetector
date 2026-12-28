"""
Grounding DINO, MM-Grounding-DINO and LLMDet checkpoints, each published by its authors or their organization on the
Hub under Apache-2.0, the license of the three projects.

Training data, as the model cards (MM-Grounding-DINO, LLMDet), the README of the project (Grounding DINO) and the paper
(COCO in the GroundingCap-1M of LLMDet) name it. Objects365 and COCO are declared; the terms of the others are not known
to ``license_kit``: GoldG, Cap4M, GRIT, V3Det, Open Images, LVIS, RefCOCO, gRefCOCO, ODinW-35 and GroundingCap-1M.

Pinned to the commits read in December 2026, with the files ``from_pretrained`` reads; the digests are those of the Hub.
"""

from license_kit import DatasetTerms, License, WorkOrigin
from model_downloader import ModelCatalog, SnapshotFile, TransformersFile, TransformersWeightsFactory

_GROUNDING_DINO: TransformersWeightsFactory = TransformersWeightsFactory(
    owner="IDEA-Research",
    origin=WorkOrigin(
        authors="Shilong Liu et al., IDEA-Research",
        project_url="https://github.com/IDEA-Research/GroundingDINO",
        paper_url="https://arxiv.org/abs/2303.05499",
    ),
    weights_license=License.APACHE_2_0,
)
_MM_GROUNDING_DINO: TransformersWeightsFactory = TransformersWeightsFactory(
    owner="openmmlab-community",
    origin=WorkOrigin(
        authors="Xiangyu Zhao et al., OpenMMLab",
        project_url="https://github.com/open-mmlab/mmdetection/tree/main/configs/mm_grounding_dino",
        paper_url="https://arxiv.org/abs/2401.02361",
    ),
    weights_license=License.APACHE_2_0,
)
_LLMDET: TransformersWeightsFactory = TransformersWeightsFactory(
    owner="iSEE-Laboratory",
    origin=WorkOrigin(
        authors="Shenghao Fu et al., iSEE-Laboratory",
        project_url="https://github.com/iSEE-Laboratory/LLMDet",
        paper_url="https://arxiv.org/abs/2501.18954",
    ),
    weights_license=License.APACHE_2_0,
)
_OBJECTS365: tuple[DatasetTerms, ...] = (DatasetTerms.OBJECTS365,)
_OBJECTS365_AND_COCO: tuple[DatasetTerms, ...] = (DatasetTerms.OBJECTS365, DatasetTerms.COCO)

_GROUNDING_DINO_PROCESSOR: tuple[SnapshotFile, ...] = (
    SnapshotFile(
        path=TransformersFile.IMAGE_PROCESSOR,
        sha256="8454179ba95e2ad22947835aad7b45862a601fc0055ab88bf1ee70892d3aea60",
        size_bytes=457,
    ),
    SnapshotFile(
        path=TransformersFile.TOKENIZER,
        sha256="d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
        size_bytes=711396,
    ),
    SnapshotFile(
        path=TransformersFile.TOKENIZER_CONFIG,
        sha256="d40ab645b68211910b9170d22433d43186a6ec8ee6fd10ba170524b25bf4fb56",
        size_bytes=1237,
    ),
)
_MM_PROCESSOR: tuple[SnapshotFile, ...] = (
    SnapshotFile(
        path=TransformersFile.IMAGE_PROCESSOR,
        sha256="c17fd68afb1f124bfb87a494d409925eec4201b3487c8a694dde64d9ce7109a3",
        size_bytes=511,
    ),
    SnapshotFile(
        path=TransformersFile.WORDPIECE_VOCABULARY,
        sha256="07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
        size_bytes=231508,
    ),
    SnapshotFile(
        path=TransformersFile.TOKENIZER_CONFIG,
        sha256="03070b03f452696da3d89489fa8a4e53730ab74ed2ae466d53923ab5376ce7b5",
        size_bytes=1319,
    ),
)
_MM_TINY_CONFIG: SnapshotFile = SnapshotFile(
    path=TransformersFile.CONFIG,
    sha256="cb8ffc83fa083aebe4a72d4714c759568b4001b32e28a1850e8c2f30c1db5923",
    size_bytes=2697,
)
_MM_BASE_CONFIG: SnapshotFile = SnapshotFile(
    path=TransformersFile.CONFIG,
    sha256="3e48e01f93f7d94b3b5301e19da35ef6b4a2b6f5c10a3c14d8e39bb72ec92291",
    size_bytes=2701,
)
_MM_LARGE_CONFIG: SnapshotFile = SnapshotFile(
    path=TransformersFile.CONFIG,
    sha256="7669f371f9ae2d642881ecd7b1769095384439c8a9e01b5f958eaed298919cb2",
    size_bytes=2727,
)


GROUNDING_DINO_WEIGHTS: ModelCatalog = ModelCatalog(
    (
        _GROUNDING_DINO.weights(
            "grounding-dino-tiny",
            "a2bb814dd30d776dcf7e30523b00659f4f141c71",
            (
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="1a2412ef99bd74bcd3c2a246fa1e48581f8889a1300c9051974741314fc042f3",
                    size_bytes=689359096,
                ),
                SnapshotFile(
                    path=TransformersFile.CONFIG,
                    sha256="eec82c5ab66e16df12a9a212e68ac011779927c2536cf9078658e35d85f0c67a",
                    size_bytes=1644,
                ),
                *_GROUNDING_DINO_PROCESSOR,
            ),
            _OBJECTS365,
        ),
        _GROUNDING_DINO.weights(
            "grounding-dino-base",
            "12bdfa3120f3e7ec7b434d90674b3396eccf88eb",
            (
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="5548f844c928c4b6f411fa8cbcc2bfa8dbbba437cb1d513975519f93c2a9ed21",
                    size_bytes=933400872,
                ),
                SnapshotFile(
                    path=TransformersFile.CONFIG,
                    sha256="eda416dae6f49419ff831b1c190ec430a060b19aae688dbaf2425a075b650608",
                    size_bytes=1737,
                ),
                *_GROUNDING_DINO_PROCESSOR,
            ),
            _OBJECTS365_AND_COCO,
        ),
        _MM_GROUNDING_DINO.weights(
            "mm_grounding_dino_tiny_o365v1_goldg",
            "80b3081e63ff7c265a9b404296d848f0f0aa0006",
            (
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="2d9bdfd0247f167a00e00fffa1dec1ee5d5861fdfb4e27fd8cc2279af6820688",
                    size_bytes=692015412,
                ),
                _MM_TINY_CONFIG,
                *_MM_PROCESSOR,
            ),
            _OBJECTS365,
        ),
        _MM_GROUNDING_DINO.weights(
            "mm_grounding_dino_tiny_o365v1_goldg_grit",
            "316ba4cdd4719c2c676aaa957898a2c010400367",
            (
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="63919bced01f1298630f49f8ef2ae89e132052cc5dd3d5bbf639c296a216a5ac",
                    size_bytes=692015412,
                ),
                _MM_TINY_CONFIG,
                *_MM_PROCESSOR,
            ),
            _OBJECTS365,
        ),
        _MM_GROUNDING_DINO.weights(
            "mm_grounding_dino_tiny_o365v1_goldg_v3det",
            "ef2053aa1e0cc9d9cee1df31ca919ee9aae4fc8e",
            (
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="ad9d9f5f8a94f1bb1ca1969e52e47ce31e97875f80ee07740c74e341839b8755",
                    size_bytes=692015412,
                ),
                _MM_TINY_CONFIG,
                *_MM_PROCESSOR,
            ),
            _OBJECTS365,
        ),
        _MM_GROUNDING_DINO.weights(
            "mm_grounding_dino_tiny_o365v1_goldg_grit_v3det",
            "c03ad389d6625dbd5577b096aee5459d0587fab2",
            (
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="b96a80838fc0ade7dd2cbb5012f0e820310644e86cdba6ba8d591c78bc2dd84e",
                    size_bytes=692015412,
                ),
                _MM_TINY_CONFIG,
                *_MM_PROCESSOR,
            ),
            _OBJECTS365,
        ),
        _MM_GROUNDING_DINO.weights(
            "mm_grounding_dino_base_o365v1_goldg_v3det",
            "6f52a61753b22842954209e4b190b22135c57bf0",
            (
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="c0b2e1d6ba3ff6c5f2737d22830157ab9859b23db6cb84e513ec3b1da66f5d8d",
                    size_bytes=936057092,
                ),
                _MM_BASE_CONFIG,
                *_MM_PROCESSOR,
            ),
            _OBJECTS365,
        ),
        _MM_GROUNDING_DINO.weights(
            "mm_grounding_dino_base_all",
            "b32293f50a56f7218d9f73ff940ffb9eba84d63c",
            (
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="29add3682812ffcb4de41248fdfb03bbefff99ac9171f28ef780c02c04131378",
                    size_bytes=936057092,
                ),
                _MM_BASE_CONFIG,
                *_MM_PROCESSOR,
            ),
            _OBJECTS365_AND_COCO,
        ),
        _MM_GROUNDING_DINO.weights(
            "mm_grounding_dino_large_o365v2_oiv6_goldg",
            "4d90c31ef3ad8f8646ccc265be14ae41a386f416",
            (
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="a47c90bed1a039ffff7486f032b1270a0b1baad68bb8807373831f9ac2e4beac",
                    size_bytes=1376363740,
                ),
                _MM_LARGE_CONFIG,
                *_MM_PROCESSOR,
            ),
            _OBJECTS365,
        ),
        _MM_GROUNDING_DINO.weights(
            "mm_grounding_dino_large_all",
            "0445d0a0ae5f0fa6be689cf7243d4d0ef4ba7de0",
            (
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="1802856b98c66cdf6c4b1e9841320f7b76b039c9cb54e88061de1c2517b53822",
                    size_bytes=1376363740,
                ),
                _MM_LARGE_CONFIG,
                *_MM_PROCESSOR,
            ),
            _OBJECTS365_AND_COCO,
        ),
        _LLMDET.weights(
            "llmdet_tiny",
            "d05199165a19320a9236396e20fca0a5e065189c",
            (
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="f0e476be3d65c7c50e13029b0adc4bb5d4e05f3eb6d7bb04856578095e6ad92f",
                    size_bytes=692015412,
                ),
                _MM_TINY_CONFIG,
                *_MM_PROCESSOR,
            ),
            _OBJECTS365_AND_COCO,
        ),
        _LLMDET.weights(
            "llmdet_base",
            "3537869413e7dca01cfd86d6ab10553b72e4fe29",
            (
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="c93836ae10b5f8220b4fa853ea1a3e1c0fb3a12fb0d085f2c42dd211f081dfb8",
                    size_bytes=936057092,
                ),
                _MM_BASE_CONFIG,
                *_MM_PROCESSOR,
            ),
            _OBJECTS365_AND_COCO,
        ),
        _LLMDET.weights(
            "llmdet_large",
            "bec37f296f05b22f6c6b39bc05a6c611239f4e31",
            (
                SnapshotFile(
                    path=TransformersFile.WEIGHTS,
                    sha256="6799bea5a4fe67ddda9ba55cf46cff06ae82653f3415e2d7d08428e02f3a0766",
                    size_bytes=1376363740,
                ),
                _MM_LARGE_CONFIG,
                *_MM_PROCESSOR,
            ),
            _OBJECTS365_AND_COCO,
        ),
    )
)
