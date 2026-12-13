# options

## Overview

Options composing `DetectorSettings`, shared by every backend. The device and precision are `inference_engine.Device` and `inference_engine.Precision`.

## Components

| Component | Description |
| --------- | ----------- |
| [backend.py](./backend.py) | `DetectorBackend`: detector family and the query kinds it supports. |
| [thresholds.py](./thresholds.py) | `DetectionThresholds`: confidence threshold and optional NMS IoU threshold. |

## Examples

```python
DetectorBackend.YOLOE.supported_prompt_kinds
DetectionThresholds(confidence_threshold=0.3, nms_iou_threshold=0.5)
```
