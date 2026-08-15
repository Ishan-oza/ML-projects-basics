# Heart Disease Classification

Binary classification project predicting the presence of heart disease from clinical patient records.

## Dataset

- **File**: `heart.csv`
- **Samples**: 918 records
- **Features**: 11 clinical features (Age, Sex, ChestPainType, RestingBP, Cholesterol, FastingBS, RestingECG, MaxHR, ExerciseAngina, Oldpeak, ST_Slope)
- **Target**: `HeartDisease` (1 = Disease, 0 = Normal)

## Workflow

1. **Data Cleaning & Anomaly Imputation**:
   - Identified invalid 0 values in `Cholesterol` (172 rows) and `RestingBP` (1 row).
   - Imputed 0s with the mean of valid non-zero values (Cholesterol: 244.64 mg/dl, RestingBP: 132.54 mm Hg).
2. **Exploratory Data Analysis (EDA)**:
   - Evaluated feature distributions, age brackets, chest pain types, and fasting blood sugar levels against heart disease status.
3. **Preprocessing**:
   - One-hot encoded categorical columns (`pd.get_dummies` with `drop_first=True`).
   - Standardized continuous features (`Age`, `RestingBP`, `Cholesterol`, `MaxHR`, `Oldpeak`) using `StandardScaler`.
4. **Feature Correlation**:
   - Evaluated Pearson correlation with the target variable.
   - Key positive correlates: `ST_Slope_Flat` (0.554), `ExerciseAngina_Y` (0.494), `Oldpeak` (0.392), `Sex_M` (0.305), `Age` (0.282).
   - Key negative correlates: `ST_Slope_Up` (-0.622), `ChestPainType_ATA` (-0.402), `MaxHR` (-0.400).
