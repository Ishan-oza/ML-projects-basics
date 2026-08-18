# Boston Housing Price Prediction

Regression project predicting median home values in Boston suburbs using feature scaling and multi-model benchmarking.

## Dataset

- **File**: `housing.csv`
- **Samples**: 506 records
- **Features**: 13 numerical input features
  - `CRIM`: Per capita crime rate by town
  - `ZN`: Proportion of residential land zoned for lots over 25,000 sq.ft.
  - `INDUS`: Proportion of non-retail business acres per town
  - `CHAS`: Charles River dummy variable (1 if tract bounds river; 0 otherwise)
  - `NOX`: Nitric oxides concentration (parts per 10 million)
  - `RM`: Average number of rooms per dwelling
  - `AGE`: Proportion of owner-occupied units built prior to 1940
  - `DIS`: Weighted distances to five Boston employment centres
  - `RAD`: Index of accessibility to radial highways
  - `TAX`: Full-value property-tax rate per $10,000
  - `PTRATIO`: Pupil-teacher ratio by town
  - `B`: 1000(Bk - 0.63)^2 where Bk is the proportion of Black residents by town
  - `LSTAT`: Percentage of lower status of the population
- **Target**: `MEDV` (Median value of owner-occupied homes in $1000's)

## Workflow

1. **Data Loading & Inspection**:
   - Loaded space-delimited data using `sep=r"\s+"` and mapped standard Boston housing column headers.
   - Verified zero missing/null values across all 506 records.
   - Analyzed distribution and binary imbalance in `CHAS` (471 non-river bounded vs 35 river bounded).

2. **Exploratory Data Analysis (EDA) & Feature Correlation**:
   - Analyzed target variable distribution (`MEDV`).
   - Evaluated Pearson correlation against `MEDV`:
     - **Strongest Positive Predictors**: `RM` (0.695), `ZN` (0.360), `B` (0.333), `DIS` (0.250).
     - **Strongest Negative Predictors**: `LSTAT` (-0.738), `PTRATIO` (-0.508), `INDUS` (-0.484), `TAX` (-0.469), `NOX` (-0.427).

3. **Data Preprocessing & Feature Scaling**:
   - Dataset contains entirely numerical features; no categorical encoding required.
   - Standardized features using `StandardScaler`.
   - Performed an 80/20 train/test split (`random_state=42`).

4. **Model Training & Comparison**:
   - Evaluated three regression algorithms:
     - **Linear Regression**: MAE = 0.347 | RMSE = 0.536 | R² = 66.90% | Adjusted R² = 62.00%
     - **Random Forest Regressor**: MAE = 0.232 | RMSE = 0.335 | R² = 87.10% | Adjusted R² = 85.20%
     - **Gradient Boosting Regressor**: MAE = 0.212 | RMSE = 0.277 | R² = 91.20% | Adjusted R² = 89.90%

## Conclusion

The non-linear ensemble models significantly outperformed standard Linear Regression. The `Gradient Boosting Regressor` achieved the best overall performance with an R² of 91.20% and MAE of 0.212, effectively capturing complex non-linear relationships between socio-economic/geographic attributes and home valuation.
