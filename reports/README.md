# Reports

Folder ini berisi hasil evaluasi model machine learning untuk klasifikasi produk berdasarkan dataset PriceRunner.

## Isi Folder

| File | Deskripsi |
|------|-----------|
| `naive_bayes_confusion_matrix.png` | Confusion matrix model Naive Bayes |
| `knn_confusion_matrix.png` | Confusion matrix model KNN |
| `decision_tree_confusion_matrix.png` | Confusion matrix model Decision Tree |

## Dataset

- Sumber: `data/pricerunner_aggregate.csv`
- Fitur: `Product Title` (setelah preprocessing TF-IDF)
- Target: `Category Label`

## Model yang Digunakan

- Multinomial Naive Bayes
- K-Nearest Neighbors (KNN)
- Decision Tree

## Cara Generate Report

Jalankan script berikut dari folder `src/`:

```bash
python evaluate.py
```

Hasil confusion matrix akan tersimpan otomatis di folder ini.
