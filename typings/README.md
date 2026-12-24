# typings

## Overview

Local stubs that fill gaps in third-party type information. Pyright-based checkers search `stubPath` (`typings`) before site-packages, and `pyproject.toml` points mypy's `mypy_path` here as well, so the modules placed here replace the installed ones for type checking only.

## Components

| Component | Responsibility |
| --------- | -------------- |
| [ultralytics/](ultralytics/) | The part of Ultralytics the YOLO-World and YOLOE backends use: `Model`, `Results`, `YOLOWorld`, `YOLOE` and `YOLOEVPDetectPredictor`. |

### ultralytics

Ultralytics is licensed under AGPL-3.0 and is an optional dependency, so the package is type checked without it. The stubs match the signatures of 8.4.80, the oldest supported version, to 8.4.228, and declare only the parameters and attributes this package uses; extend them when a backend uses more.
