# settings

## Overview

What decides which detector runs and how: the `detector` section of a YAML preset.

## Components

| Component | Description |
| --------- | ----------- |
| [detector.py](./detector.py) | `DetectorSettings`: backend, weights, thresholds and execution. |
| [thresholds.py](./thresholds.py) | `DetectionThresholds`: confidence threshold and optional NMS IoU threshold. |
