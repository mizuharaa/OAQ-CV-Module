"""Fine-tune YOLO26n on the labeled OAQ piece dataset."""
from __future__ import annotations

from pathlib import Path

import yaml
from ultralytics import YOLO


def train(config_path: str | Path) -> None:
    config = yaml.safe_load(Path(config_path).read_text())

    model = YOLO(config["model"])
    model.train(
        data=config["data"],
        epochs=config["epochs"],
        imgsz=config["imgsz"],
        batch=config["batch"],
        patience=config["patience"],
        project=config["project"],
        name=config["name"],
        seed=config["seed"],
    )
