# -*- coding: utf-8 -*-
"""
Created on Mon Jan 12 21:39:19 2026

@author: ksita
"""

import os
import cv2
from ultralytics import YOLO
from pathlib import Path

# Hindari konflik OpenMP
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"


def main():
    # ================= AUTO-DETECT MODEL TERBARU =================
    runs_dir = Path.home() / "runs" / "detect"
    best_models = list(runs_dir.glob("train*/weights/best.pt"))

    assert best_models, "Tidak ditemukan model best.pt hasil training"

    model_path = max(best_models, key=lambda p: p.stat().st_mtime)

    print(f"Memuat model: {model_path}")
    model = YOLO(str(model_path))

    # ================= BUKA WEBCAM =================
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        raise RuntimeError("Kamera tidak dapat dibuka")

    print("Tekan 'q' untuk keluar")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Inferensi
        results = model.predict(
            source=frame,
            conf=0.25,
            iou=0.5,
            
            device="cpu",
            verbose=False
        )

        # Frame hasil anotasi
        annotated_frame = results[0].plot()

        cv2.imshow("Deteksi Buah (YOLOv8)", annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
