# Heart Disease Classification & Exploratory Analysis

## Project Overview
Cardiovascular diseases (CVDs) are the leading cause of death globally. Early identification and risk assessment are critical for preventative healthcare. This project performs an in-depth data cleaning, automated & visual exploratory data analysis (EDA), biological anomaly imputation, standardization, and statistical correlation screening on the **Heart Disease Dataset** to identify the most critical risk factors for heart failure.

* **Notebook**: [`Heart-Disease.ipynb`](file:///home/ishan/Downloads/01-project/05-ML_Projects/Classification/Heart_Disease/Heart-Disease.ipynb)
* **Dataset**: [`heart.csv`](file:///home/ishan/Downloads/01-project/05-ML_Projects/Classification/Heart_Disease/heart.csv)
* **Target Variable**: `HeartDisease` (Binary: `1` = Heart Disease, `0` = Normal)

---

## Dataset Details

The dataset contains **918 patient records** and **12 clinical attributes**:

| Feature Name | Type | Description | Values / Range |
| :--- | :--- | :--- | :--- |
| **`Age`** | Numeric | Age of the patient | $28 - 77$ years |
| **`Sex`** | Categorical | Sex of the patient | `M` (Male), `F` (Female) |
| **`ChestPainType`** | Categorical | Chest pain type | `TA` (Typical Angina), `ATA` (Atypical Angina), `NAP` (Non-Anginal Pain), `ASY` (Asymptomatic) |
| **`RestingBP`** | Numeric | Resting blood pressure in mm Hg | $0 - 200$ (contains biological anomaly 0) |
| **`Cholesterol`** | Numeric | Serum cholesterol in mm/dl | $0 - 603$ (contains biological anomaly 0) |
| **`FastingBS`** | Binary | Fasting blood sugar | `1`: FastingBS > 120 mg/dl, `0`: Otherwise |
| **`RestingECG`** | Categorical | Resting electrocardiogram results | `Normal`, `ST` (ST-T wave abnormality), `LVH` (Left ventricular hypertrophy) |
| **`MaxHR`** | Numeric | Maximum heart rate achieved | $60 - 202$ bpm |
| **`ExerciseAngina`**| Categorical | Exercise-induced angina | `Y` (Yes), `N` (No) |
| **`Oldpeak`** | Numeric | ST depression induced by exercise | $-2.6 - 6.2$ |
| **`ST_Slope`** | Categorical | Slope of the peak exercise ST segment | `Up` (Upsloping), `Flat` (Flat), `Down` (Downsloping) |
| **`HeartDisease`** | Binary (Target)| Presence of heart disease | `1` (Disease: 508 cases, 55.3%), `0` (Normal: 410 cases, 44.7%) |

---

## Data Processing Pipeline

```mermaid
flowchart LR
    A["Raw Data (918 rows)"] --> B["Anomaly Detection (0 in BP/Chol)"]
    B --> C["Conditional Mean Imputation"]
    C --> D["EDA (sheryanalysis + Seaborn)"]
    D --> E["One-Hot Dummy Encoding"]
    E --> F["StandardScaler Normalization"]
    F --> G["Pearson Correlation Ranking"]
```

### 1. Handling Biological Anomalies & Zero Imputation
- Physiological parameters like **Serum Cholesterol** and **Resting Blood Pressure** cannot naturally be 0 in living patients.
- **172 zero entries** in `Cholesterol` and **1 zero entry** in `RestingBP` were identified as missing/erroneous entries.
- Imputed 0s using the mean of valid, non-zero recordings:
  - $\text{Cholesterol Mean (non-zero)} = 244.64 \text{ mm/dl}$
  - $\text{RestingBP Mean (non-zero)} = 132.54 \text{ mm Hg}$
- Verified normality improvements before and after imputation via KDE histograms.

### 2. Automated & Visual Exploratory Data Analysis (EDA)
- **`sheryanalysis`**: Employed `sheryanalysis.analyze(df)` for automated structure diagnostics and metadata extraction.
- **Categorical Risk Distributions**:
  - `Sex`: Males represent a disproportionately higher share of positive heart disease cases.
  - `ChestPainType`: Patients with Asymptomatic (`ASY`) pain showed significantly higher disease rates compared to `ATA` and `NAP`.
  - `FastingBS`: Elevated fasting blood sugar (> 120 mg/dl) is strongly associated with disease incidence.
- **Continuous Distributions**:
  - `Age` (Violin Plot): Older age brackets show a noticeable upward shift in CVD probability.
  - `Cholesterol` (Box Plot) & `MaxHR`: Patients with lower maximum heart rates exhibited higher disease risk.

### 3. Encoding & Feature Standardization
- **One-Hot Encoding**: Applied `pd.get_dummies(df, drop_first=True)` to prevent multicollinearity across `Sex`, `ChestPainType`, `RestingECG`, `ExerciseAngina`, and `ST_Slope`.
- **Standardization**: Continuous features (`Age`, `RestingBP`, `Cholesterol`, `MaxHR`, `Oldpeak`) scaled using `StandardScaler`:
  $$z = \frac{x - \mu}{\sigma}$$

---

## Statistical Correlation Analysis

Pearson correlation ($r$) computed with respect to `HeartDisease`:

| Rank | Feature | Pearson Correlation ($r$) | Interpretation |
| :---: | :--- | :---: | :--- |
| 1 | **`ST_Slope_Flat`** | **+0.554** | Strong positive indicator of coronary pathology |
| 2 | **`ExerciseAngina_Y`** | **+0.494** | Strong positive risk factor |
| 3 | **`Oldpeak`** | **+0.392** | Higher ST depression strongly correlates with heart disease |
| 4 | **`Sex_M`** | **+0.305** | Higher disease prevalence in male demographics |
| 5 | **`Age`** | **+0.282** | Positive linear risk factor with advancing age |
| 6 | **`FastingBS`** | **+0.267** | Diabetic/high blood sugar indicator |
| 7 | **`RestingBP`** | **+0.108** | Slight positive association |
| 8 | **`MaxHR`** | **-0.400** | Strong negative correlate (lower max HR indicates compromised cardiac function) |
| 9 | **`ChestPainType_ATA`** | **-0.402** | Atypical angina inversely correlated with heart failure |
| 10 | **`ST_Slope_Up`** | **-0.622** | Normal upsloping ST segment indicates healthy cardiac response |

---

