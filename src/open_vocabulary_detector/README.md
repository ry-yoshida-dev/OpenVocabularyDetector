# open_vocabulary_detector

## Overview

Model-independent interface, prompt, settings and result types for open-vocabulary detection, the YAML presets of every supported model, and the backends implementing the interface.

## Components

| Component | Description |
| --------- | ----------- |
| [detector.py](./detector.py) | `OpenVocabularyDetector`, the runtime-independent base with `detect` and `detect_images`. |
| [detector_loader.py](./detector_loader.py) | `DetectorLoader`, which loads the detector of its settings. |
| [presets.py](./presets.py) | `DETECTOR_PRESETS`, the presets of `config/` by name. |
| [settings/](./settings/README.md) | `DetectorSettings`, everything needed to load and run a detector. |
| [cache/](./cache/README.md) | Query embedding caches. |
| [config/](./config/README.md) | YAML presets of every backend, buildable into `DetectorSettings`. |
| [prompt/](./prompt/README.md) | `Prompt` and its query types. |
| [results/](./results/README.md) | `DetectionResult` and `Detection`. |
| [backends/](./backends/README.md) | `DetectorBackend` and its detectors, one sub-package per backend. |
| [loading/](./loading/README.md) | `CheckpointLoader`, how the checkpoint of a backend becomes its detector. |
| [export/](./export/README.md) | Export of OWL-ViT and OWLv2 to ONNX Runtime and Triton. |

## Examples

```python
detector = DetectorLoader.load(DETECTOR_PRESETS.load("owl_vit/v2_base_patch16"))

result = detector.detect(image, Prompt.from_class_names(("cat", "dog")))
results = detector.detect_images(images, Prompt.from_texts({"car": ("car", "suv", "taxi")}))
```
