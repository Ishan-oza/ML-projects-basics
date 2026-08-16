# Student Exam Performance Prediction

Regression project predicting student exam performance based on academic habits, parental involvement, and environmental factors.

## Dataset

- **File**: `StudentPerformanceFactors.csv`
- **Samples**: 6,607 records
- **Features**: 19 input features (6 numerical, 13 categorical)
  - **Numerical**: `Hours_Studied`, `Attendance`, `Sleep_Hours`, `Previous_Scores`, `Tutoring_Sessions`, `Physical_Activity`
  - **Categorical**: `Parental_Involvement`, `Access_to_Resources`, `Extracurricular_Activities`, `Motivation_Level`, `Internet_Access`, `Family_Income`, `Teacher_Quality`, `School_Type`, `Peer_Influence`, `Learning_Disabilities`, `Parental_Education_Level`, `Distance_from_Home`, `Gender`
- **Target**: `Exam_Score` (continuous score ranging from 55 to 101)

## Workflow

1. **Data Cleaning & Missing Value Imputation**:
   - Identified missing values in three categorical columns: `Teacher_Quality` (78 nulls), `Parental_Education_Level` (90 nulls), and `Distance_from_Home` (67 nulls).
   - Imputed nulls with their respective column modes (`Medium`, `High School`, and `Near`).

2. **Exploratory Data Analysis (EDA) & Feature Correlation**:
   - Analyzed target distribution: `Exam_Score` is heavily concentrated between 60 and 78 (mean ~67.24), with only 48 samples scoring >= 80.
   - Evaluated Pearson correlation with `Exam_Score`:
     - `Attendance`: 0.581 (strongest positive predictor)
     - `Hours_Studied`: 0.445
     - `Previous_Scores`: 0.175
     - `Tutoring_Sessions`: 0.157
     - `Physical_Activity`: 0.028
     - `Sleep_Hours`: -0.017

3. **Data Preprocessing & Feature Scaling**:
   - Converted categorical features using One-Hot Encoding (`pd.get_dummies` with `drop_first=True`).
   - Standardized continuous numerical features using `StandardScaler`.
   - Performed 67/33 train/test split (`random_state=42`).

4. **Model Training & Comparison**:
   - Evaluated three regression algorithms:
     - **Linear Regression**: MAE = 0.464 | RMSE = 1.800 | R² = 76.50% | Adjusted R² = 76.20%
     - **Gradient Boosting Regressor** (`n_estimators=300, lr=0.05, max_depth=3`): MAE = 0.729 | RMSE = 1.910 | R² = 73.60%
     - **Random Forest Regressor** (`n_estimators=300`): MAE = 1.212 | RMSE = 2.236 | R² = 63.80%

5. **Residual & Error Diagnostics**:
   - Residual distribution confirmed near-zero errors for typical score ranges (60–78).
   - Revealed underprediction on extreme scores (>80) due to severe scarcity of high-score samples in training data.

## Conclusion

Linear Regression achieved the strongest performance with an R² of 76.50% and MAE of 0.464. Tree-based models (Random Forest and Gradient Boosting) experienced higher error due to data imbalance in the upper tail of exam scores.
