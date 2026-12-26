# EEE8097 MSc Major Project
# ✋ Hand Movement Classification from sEMG Signals
https://badaseshirishab.github.io/EEE8097-MSc-Major-Project/

Comparing classical machine learning and deep learning models for recognising hand movements from surface electromyography (sEMG).

![Python](https://img.shields.io/badge/Python-3-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-ff6f00)

## 📌 Overview

This project classifies **13 classes** (rest plus 12 movements) from **10-channel sEMG** recordings, and compares five models on accuracy, inference time and size.

## 📊 Results

| Model | Test accuracy | Macro F1 | Inference time* | Size |
|---|---|---|---|---|
| 🥇 Random Forest | **86.7%** | 0.86 | 8.91 s | 100 trees |
| 🥈 KNN | 84.8% | 0.84 | 2.81 s | k = 5 |
| 🥉 LSTM | 72.9% | 0.71 | 10.56 s | 42,113 params |
| Stacked BiLSTM | 69.5% | 0.67 | 21.50 s | 134,285 params |
| 1D CNN | 66.3% | 0.65 | 5.67 s | 14,469 params |

\*Time to predict all 101,564 test samples.

**Key observation:** rest (class 0) is the hardest class for every model.

## 🔧 Pipeline

```mermaid
flowchart LR
    A[Raw sEMG<br>101,014 × 10] --> B[Standardise]
    B --> C[PCA 95%<br>7 components]
    C --> D[SMOTE<br>507,819 samples]
    D --> E[80/20 split]
    E --> F[RF · KNN · CNN · LSTM · BiLSTM]
```

## 🧠 Models

| Model | Architecture |
|---|---|
| Random Forest | scikit-learn defaults, `random_state=42` |
| KNN | scikit-learn defaults |
| CNN | Conv1D(64) → MaxPool → Dense(100) → Softmax, 20 epochs |
| LSTM | LSTM(100) → Softmax, 10 epochs |
| Stacked BiLSTM | 2 × BiLSTM(64) with dropout 0.5 → Softmax, 10 epochs |

The notebook calls the last model "XLSTM". It is a stacked bidirectional LSTM, not the published xLSTM architecture.

## 🚀 Getting started

```bash
pip install numpy scipy matplotlib seaborn scikit-learn imbalanced-learn tensorflow jupyter
```

1. Obtain `S1_A1_E1.mat` and place it in the project root. The file must contain the `emg` and `stimulus` arrays.
2. Open the notebook with `jupyter notebook`, or upload it to Google Colab.
3. Run all cells.

## ⚠️ Limitations

- Scaling, PCA and SMOTE are applied **before** the train/test split, and samples are split at random. The reported accuracies are likely optimistic.
- Results come from a **single recording file**, so they do not show how well the models work on new people.
- Each input is a single time sample, so the deep models do not learn patterns over time.

## 🔭 Future work

- [ ] Split by movement repetition, and fit preprocessing on training data only
- [ ] Use sliding windows with time-domain features (RMS, MAV, zero crossings)
- [ ] Evaluate across multiple subjects

## 👤 Author

**Rishab Ajeyakumar Badaseshi**
[LinkedIn](https://www.linkedin.com/in/rbadaseshi/) · [Portfolio](https://tinyurl.com/Rishab-A-Badaseshi)
