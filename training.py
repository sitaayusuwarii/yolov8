# -*- coding: utf-8 -*-
"""
Created on Mon Jan 12 20:19:28 2026

@author: ksita
"""


import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from ultralytics import YOLO
from pathlib import Path

def main():
    # Path dataset UAS
    dataset_yaml = (
        Path.home()
        / "Documents"
        / "Computer Vision"
        / "uas"
        / "dataset_buah"
        / "data.yaml"
    )

    assert dataset_yaml.exists(), f"File data.yaml tidak ditemukan di: {dataset_yaml}"

    print(f"Menggunakan dataset: {dataset_yaml}")

    # Load model YOLOv8
    model = YOLO("yolov8s.pt")

    # Training
    model.train(
        data=str(dataset_yaml),
        epochs=100,
        imgsz=640,
        batch=16,
        patience=10,
        lr0=0.001,
        lrf=0.01,
        optimizer="AdamW",
        weight_decay=0.001,
        device="cpu"  
    )

if __name__ == "__main__":
    main()
