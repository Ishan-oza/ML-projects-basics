# Medical Insurance Cost Prediction

Regression project predicting individual medical charges using feature engineering and statistical feature selection.

## Dataset

- **File**: `insurance.csv`
- **Samples**: 1,338 records (1 duplicate dropped -> 1,337 records)
- **Features**: `age`, `sex`, `bmi`, `children`, `smoker`, `region`
- **Target**: `charges` (in USD)

## Workflow

1. **Data Cleaning & Binary Mapping**:
   - Dropped duplicate entries.
   - Mapped binary features: `sex` to `is_female` (0/1) and `smoker` to `is_smoker` (0/1).
2. **Feature Engineering**:
   - Created clinical BMI categories (`Underweight`, `Normal`, `Overweight`, `Obese`) using standard BMI thresholds.
   - Scaled continuous features (`age`, `bmi`, `children`) using `StandardScaler`.
3. **Statistical Feature Selection**:
   - **Pearson Correlation**: Evaluated linear association with charges (highest: `is_smoker` at 0.787, `age` at 0.298).
   - **Chi-Square Test of Independence**: Tested categorical variables against binned charge quartiles at alpha = 0.05.
   - Final selected features: `age`, `is_female`, `bmi`, `children`, `is_smoker`, `region_southeast`, `bmi_category_Obese`.
4. **Model Training & Evaluation**:
   - Model: Multiple Linear Regression (80/20 train/test split).
   - Results: R² = 80.41%, Adjusted R² = 79.88%.
