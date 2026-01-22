# -*- coding: utf-8 -*-
"""
Created on Mon Jan 12 21:11:26 2026

@author: ksita
"""
import os
import matplotlib.pyplot as plt
from ultralytics import YOLO
from pathlib import Path

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

def plot_bar_chart(class_names, values, title, ylabel, filename):
    plt.figure(figsize=(10,6))
    plt.bar(class_names, values, color='teal')
    plt.ylim(0, 1)
    plt.title(title)
    plt.xlabel("Kelas")
    plt.ylabel(ylabel)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    save_path = Path.cwd() / filename
    plt.savefig(save_path)
    print(f"Grafik {title} disimpan sebagai: {save_path}")
    plt.close()

def main():
    # Path project UAS
    project_path = Path.home() / "Documents" / "Computer Vision" / "uas"

    # Path model
   # Auto-detect model terbaik terbaru
    runs_dir = Path.home() / "runs" / "detect"
    best_models = list(runs_dir.glob("train*/weights/best.pt"))
    
    assert best_models, "Tidak ditemukan model best.pt hasil training"
    
    model_path = max(best_models, key=lambda p: p.stat().st_mtime)


    # Path dataset
    dataset_path = project_path / "dataset_buah"
    data_yaml = dataset_path / "data.yaml"

    assert model_path.exists(), f"Model tidak ditemukan: {model_path}"
    assert data_yaml.exists(), f"data.yaml tidak ditemukan: {data_yaml}"

    print(f"Model     : {model_path}")
    print(f"Dataset   : {dataset_path}")

    model = YOLO(str(model_path))
    metrics = model.val(data=str(data_yaml), split="val", device="cpu")

    # Ringkasan hasil
    print("\nHasil Evaluasi Model:")
    print(f"- mAP@0.5      : {metrics.box.map50:.3f}")
    print(f"- mAP@0.5:0.95 : {metrics.box.map:.3f}")
    print(f"- Precision    : {metrics.box.mp:.3f}")
    print(f"- Recall       : {metrics.box.mr:.3f}")

        # ================= PER KELAS (AMAN, SEMUA DITAMPILKAN) =================
    class_names = list(model.names.values()) if isinstance(model.names, dict) else list(model.names)

    ap50_list = []
    precision_list = []
    recall_list = []

    num_classes = len(metrics.box.p)  # jumlah kelas valid dari metrics

    print("\nHasil Per Kelas:")
    for i in range(num_classes):
        cls_name = class_names[i]

        p, r, ap50, *_ = metrics.box.class_result(i)

        print(f"- {cls_name:<20} | Precision: {p:.3f} | Recall: {r:.3f} | AP50: {ap50:.3f}")

        precision_list.append(p)
        recall_list.append(r)
        ap50_list.append(ap50)

    # ================= GRAFIK =================
    plot_bar_chart(
        class_names[:num_classes],
        ap50_list,
        "AP@0.5 per kelas",
        "AP@0.5",
        "ap50_per_class.png"
    )

    plot_bar_chart(
        class_names[:num_classes],
        precision_list,
        "Precision per kelas",
        "Precision",
        "precision_per_class.png"
    )

    plot_bar_chart(
        class_names[:num_classes],
        recall_list,
        "Recall per kelas",
        "Recall",
        "recall_per_class.png"
    )

    # Prediksi visual (data valid)
    pred_source = dataset_path / "valid" / "images"
    preds = model.predict(source=str(pred_source), save=True)

    if isinstance(preds, list) and hasattr(preds[0], 'save_dir'):
        print(f"\nHasil deteksi disimpan di: {preds[0].save_dir}")

if __name__ == "__main__":
    main()

