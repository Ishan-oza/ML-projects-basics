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
    ├── Boston_Housing/
    │   ├── boston-house-prices.ipynb
    │   └── housing.csv
    ├── Ford_Car_Price/
    │   ├── car_price.ipynb
    │   └── ford.csv
    ├── Insurance/
    │   ├── 01-insurance-project.ipynb
    │   └── insurance.csv
    └── Student_Performance/
        ├── student-performance-factors.ipynb
        └── StudentPerformanceFactors.csv
```

## Projects Overview

### Classification

- **Heart Disease Prediction (`Classification/Heart_Disease`)**
  - **Dataset**: `heart.csv` (918 rows, 12 features)
  - **Task**: Predict whether a patient has heart disease (Binary Classification).
  - **Key Steps**: Handling biological zero-value anomalies (Cholesterol and RestingBP), exploratory data analysis, one-hot encoding, feature standardization, and Pearson correlation ranking.

### Regression

- **Boston Housing Price Prediction (`Regresion/Boston_Housing`)**
  - **Dataset**: `housing.csv` (506 rows, 14 features)
  - **Task**: Predict median value of owner-occupied homes in $1000's.
  - **Key Steps**: Exploratory data analysis, correlation ranking, feature standardization with `StandardScaler`, and multi-model evaluation.
  - **Results**: Gradient Boosting Regressor achieved the highest performance with an R² of 91.20% (MAE = 0.212, RMSE = 0.277), outperforming Random Forest (R² = 87.10%) and Linear Regression (R² = 66.90%).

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

- **Student Exam Performance Prediction (`Regresion/Student_Performance`)**
  - **Dataset**: `StudentPerformanceFactors.csv` (6,607 rows, 20 features)
  - **Task**: Predict student exam scores based on study habits, parental involvement, and school environment.
  - **Key Steps**: Mode imputation for missing values in categorical columns, Pearson correlation analysis, One-Hot Encoding, feature standardization, residual diagnostics, and multi-model benchmarking.
  - **Results**: Linear Regression achieved an R² of 76.50% (MAE = 0.464, RMSE = 1.800), outperforming Random Forest (R² = 63.80%) and Gradient Boosting (R² = 73.60%).


