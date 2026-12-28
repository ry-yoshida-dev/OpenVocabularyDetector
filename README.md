# OpenVocabularyDetector

## Overview

`open_vocabulary_detector` puts open-vocabulary object detectors behind one interface, so that models can be swapped and compared by changing configuration only. Application code builds a `Prompt` that maps each class name to text phrases (`TextQuery`), reference images (`VisualQuery`) or both, calls one `OpenVocabularyDetector`, and reads one `DetectionResult` type with [Geometry](https://github.com/ry-yoshida-dev/Geometry) boxes in absolute XYXY pixels and confidences in `[0, 1]`. Which model runs is decided by a `DetectorSettings`, normally built from a YAML [preset](src/open_vocabulary_detector/config/README.md).

| Backend | Models | Library | Text queries | Visual queries | Presets |
| ------- | ------ | ------- | :----------: | :------------: | ------- |
| `grounding_dino` | Grounding DINO, MM-Grounding-DINO, LLMDet | `transformers` | yes | - | `original_tiny`, `original_base`, `mm_*`, `llmdet_tiny` ... `llmdet_large` |
| `owl_vit` | OWL-ViT, OWLv2 | `transformers` | yes | yes | `v1_base_patch32`, `v1_base_patch16`, `v1_large_patch14`, `v2_base_patch16[_ensemble]`, `v2_large_patch14[_ensemble]` |
| `omdet_turbo` | OmDet-Turbo | `transformers` + `timm` (optional) | yes | - | `swin_tiny` |
| `florence2` | Florence-2 | `transformers` | yes | - | `base`, `base_ft`, `large`, `large_ft` |
| `yolo_world` | YOLO-World | Ultralytics (optional, AGPL-3.0) | yes | - | `s`, `m`, `l`, `x` |
| `yoloe` | YOLOE | Ultralytics (optional, AGPL-3.0) | yes | yes | `26n` ... `26x`, `11s` ... `11l`, `v8s` ... `v8l` |

OWL-ViT and OWLv2 also run on ONNX Runtime or a Triton Inference Server after `DetectorExporter` has exported them, with the same detector code and results. Backends with visual queries accept both kinds mixed in one prompt, even within one class. Florence-2 is generative and gives no scores: every box has confidence `1.0`, and inference time grows with the number of queries.

## Installation

```bash
uv pip install open-vocabulary-detector --extra-index-url https://ry-yoshida-dev.github.io/python-index/simple/
```

OmDet-Turbo needs `timm`, and YOLO-World and YOLOE need Ultralytics, which is licensed under AGPL-3.0; install these extras only when needed and, for Ultralytics, when its license terms are acceptable for your use:

```bash
uv pip install "open-vocabulary-detector[omdet-turbo]" --extra-index-url https://ry-yoshida-dev.github.io/python-index/simple/
uv pip install "open-vocabulary-detector[ultralytics]" "clip @ git+https://github.com/ultralytics/CLIP.git" --extra-index-url https://ry-yoshida-dev.github.io/python-index/simple/  # uv takes the CLIP from GitHub only when it is named
uv pip install "open-vocabulary-detector[onnx]" --extra-index-url https://ry-yoshida-dev.github.io/python-index/simple/  # ONNX export and ONNX Runtime; use onnxruntime-gpu instead of onnxruntime for CUDA and TensorRT
uv pip install "open-vocabulary-detector[onnx,triton]" --extra-index-url https://ry-yoshida-dev.github.io/python-index/simple/  # also the Triton Inference Server client
```

## Usage

Load a preset, then run any model with the same code; `DETECTOR_PRESETS.load_file(path)` reads an edited copy:

```python
from open_vocabulary_detector import DETECTOR_PRESETS, DetectorLoader, Prompt

settings = DETECTOR_PRESETS.load("owl_vit/v2_base_patch16_ensemble")
detector = DetectorLoader.load(settings)

results = detector.detect_images(images, Prompt.from_class_names(("person", "bus", "traffic light")))
for detection in results[0].filter_by_confidence(0.5):
    print(detection.class_name, detection.confidence, detection.box.value)
```

`settings.weights` names a checkpoint the package pins by commit, digest and license, or any other one with the license you state. `detector.license` is that license, and a `ModelDownloader` with a use policy refuses weights whose terms do not permit your use before downloading them:

```python
import dataclasses

from license_kit import IntendedUse, License, UsePolicy
from model_downloader import ModelDownloader, WeightsSettings

own_weights = WeightsSettings(name="path/to/finetuned_owlv2", license=License.APACHE_2_0)
settings = dataclasses.replace(settings, weights=own_weights)
detector = DetectorLoader.load(settings, ModelDownloader(use_policy=UsePolicy(intended_use=IntendedUse(...))))
```

YOLO-World and YOLOE files are pickles of whole model objects, which Ultralytics downloads and unpickles itself; only their license is checked.

Give a class several phrases; `detection.matched_query` tells which one matched, and `nms_iou_threshold` merges boxes found by different queries of one class:

```python
prompt = Prompt.from_texts({"car": ("car", "suv", "van", "taxi"), "person": ("person",)})
for detection in detector.detect(image, prompt):
    print(detection.class_name, detection.matched_query, detection.confidence)
```

Mix text and reference images (OWL-ViT, OWLv2 or YOLOE):

```python
from open_vocabulary_detector import Prompt, TextQuery, VisualQuery, VisualReference

van_references = (VisualReference(image=van_image_1, boxes=boxes_1), VisualReference(image=van_image_2, boxes=boxes_2))
prompt = Prompt({"car": (TextQuery("car"), TextQuery("suv"), VisualQuery(van_references))})
result = detector.detect(image, prompt)
```

Export OWL-ViT or OWLv2 to ONNX once, then run it with ONNX Runtime; text and visual queries work as before:

```python
import dataclasses
from pathlib import Path

from inference_engine import OnnxAccelerator, OnnxRuntimeOptions, RuntimeKind, RuntimeSettings, TensorRTOptions
from model_downloader import WeightsSettings
from open_vocabulary_detector.export import DetectorExporter

DetectorExporter().export(settings, Path("exports/owlv2"))
detector = DetectorLoader.load(
    dataclasses.replace(
        settings, weights=WeightsSettings(name="exports/owlv2"), execution=RuntimeSettings(runtime=RuntimeKind.ONNX)
    )
)

# TensorRT through ONNX Runtime, falling back to CUDA and the CPU, with FP16 kernels and cached engines
execution = RuntimeSettings(
    runtime=RuntimeKind.ONNX,
    onnx_runtime=OnnxRuntimeOptions(
        accelerator=OnnxAccelerator.TENSORRT,
        tensorrt=TensorRTOptions(is_fp16_enabled=True, engine_cache_directory="exports/owlv2/trt_engines"),
    ),
)
detector = DetectorLoader.load(
    dataclasses.replace(settings, weights=WeightsSettings(name="exports/owlv2"), execution=execution)
)
```

Or export it as a Triton model repository, serve it, and detect through the server; the export directory keeps the processor the client needs:

```python
from inference_engine import OnnxExportSettings, Precision, TritonModelConfig, TritonProtocol

DetectorExporter().export(
    settings,
    Path("exports/owlv2_triton"),
    OnnxExportSettings(
        runtime=RuntimeKind.TRITON,
        triton_model_name_prefix="owlv2",
        triton_model=TritonModelConfig(tensorrt_precision=Precision.FLOAT16),
    ),
)
# tritonserver --model-repository=exports/owlv2_triton/model_repository
execution = RuntimeSettings(
    runtime=RuntimeKind.TRITON, triton_url="localhost:8001", triton_protocol=TritonProtocol.GRPC
)
detector = DetectorLoader.load(
    dataclasses.replace(settings, weights=WeightsSettings(name="exports/owlv2_triton"), execution=execution)
)
```

See [examples/](examples/README.md) for a command-line script over a directory.

## Development

```bash
uv sync --all-extras
```

The Ultralytics backends are type checked against the stubs in [typings/](typings/README.md), so the `ultralytics` extra is not needed.
