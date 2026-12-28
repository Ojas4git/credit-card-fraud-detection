<div align="center">

# Credit Card Fraud Detection

**Logistic Regression on highly imbalanced transaction data, with an explainable web interface**

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)

[**Live Application**](https://ds-credit-card-fraud-detection.streamlit.app)

<img src="fraud-preview.png" alt="Fraud detection console showing a flagged transaction and feature contributions" width="800">

</div>

---

## Overview

Fraud is rare: only **492 of 284,807** transactions (0.17%) in this dataset are fraudulent. A model that flags nothing would be 99.83% accurate and still useless. This project studies that problem and focuses on recall and precision instead of accuracy.

## Features

| Feature | Description |
|---|---|
| Transaction analysis | Scores a single transaction using all 30 inputs |
| Explainability | Shows how each feature pushed the score |
| Adjustable threshold | Trades missed fraud against false alarms |
| Batch scan | Scores a CSV file and reports performance when labels are present |
| Demo scenarios | Illustrative cleared, watch and flagged examples |

## Method

```mermaid
flowchart LR
    A[284,807 transactions] --> B[Undersample<br>492 fraud + 492 normal]
    B --> C[80/20 split]
    C --> D[Logistic Regression]
    D --> E[Fraud score]
    E --> F[Threshold]
    F --> G[Flag or clear]
```

**Inputs:** `Time`, `V1` to `V28` (anonymised components) and `Amount`.

## Results

| Model | Test data | Precision | Recall | F1 |
|---|---|---:|---:|---:|
| Trained on full data | Imbalanced, 98 frauds | 0.80 | 0.52 | 0.63 |
| Trained on undersampled data | Balanced sample | ~0.91 | ~0.90 | ~0.90 |

**These two rows are not directly comparable**, because they were tested on different class mixes.

### What this means in practice

Precision on a balanced sample overstates real-world precision. If the balanced-sample figures hold, the estimated precision at the true fraud rate of 0.17% is only about **2%**. This is a calculated estimate, not a measurement.

## Limitations

- The undersampled model was not evaluated on an untouched, imbalanced test set.
- Features were not scaled before training.
- Undersampling discards most normal transactions.
- The sampling and second split had no fixed random seed, so results vary between runs.
- Demo scenarios are made-up values, not real transactions.
- This is an educational project, not a production fraud system.

## Getting started

```bash
git clone https://github.com/Ojas4git/Credit-Card-Fraud-Detection.git
cd Credit-Card-Fraud-Detection
pip install -r requirements.txt
streamlit run app.py
```

The app runs with the saved model. To retrain, obtain `creditcard.csv` (the public credit card fraud dataset, available on Kaggle), place it in the project folder and run the notebook.

## Project structure

```text
Credit-Card-Fraud-Detection/
├── .streamlit/
│   └── config.toml
├── app.py
├── fraud_model.pkl
├── credit_card_fraud_detection.ipynb
├── requirements.txt
├── fraud-preview.png
└── README.md
```

## Roadmap

- [ ] Split before resampling and test on imbalanced data
- [ ] Scale features
- [ ] Compare class weighting, SMOTE and tree-based models
- [ ] Report precision-recall AUC
- [ ] Choose the threshold on a validation set

## Author

**Ojas Savkar**
[GitHub](https://github.com/Ojas4git)
