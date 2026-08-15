# Machine Learning Projects: Basics

A collection of beginner to intermediate Machine Learning practice projects covering supervised learning (Classification and Regression).

## Directory Structure

```text
05-ML_Projects/
├── Classification/
│   └── Heart_Disease/
│       ├── Heart-Disease.ipynb
│       └── heart.csv
└── Regresion/
    ├── Ford_Car_Price/
    │   ├── car_price.ipynb
    │   └── ford.csv
    └── Insurance/
        ├── 01-insurance-project.ipynb
        └── insurance.csv
```

## Projects Overview

### Classification

- **Heart Disease Prediction (`Classification/Heart_Disease`)**
  - **Dataset**: `heart.csv` (918 rows, 12 features)
  - **Task**: Predict whether a patient has heart disease (Binary Classification).
  - **Key Steps**: Handling biological zero-value anomalies (Cholesterol and RestingBP), exploratory data analysis, one-hot encoding, feature standardization, and Pearson correlation ranking.

### Regression

- **Ford Car Price Prediction (`Regresion/Ford_Car_Price`)**
  - **Dataset**: `ford.csv` (17,966 rows, 9 features)
  - **Task**: Predict used car selling prices in GBP.
  - **Key Steps**: EDA, comparison between One-Hot Encoding and Label Encoding, feature scaling, and linear regression evaluation.
  - **Results**: One-Hot Encoding achieved an R² score of 83.97% compared to 73.10% with Label Encoding.

- **Medical Insurance Cost Prediction (`Regresion/Insurance`)**
  - **Dataset**: `insurance.csv` (1,338 rows, 7 features)
  - **Task**: Predict individual medical insurance charges in USD.
  - **Key Steps**: Deduplication, BMI feature engineering into clinical categories, dual feature selection (Pearson correlation and Chi-Square test of independence), and linear regression.
  - **Results**: Linear regression achieved an R² score of 80.41% and an Adjusted R² of 79.88%.


