# Machine Learning Projects: End-to-End Practice

Welcome to the **ML Projects** repository! This repository contains end-to-end Machine Learning implementations covering **Supervised Learning** across both **Classification** and **Regression** domains.

Each project walks through the complete data science lifecycle:
1. **Exploratory Data Analysis (EDA)** & Automated Data Profiling
2. **Data Cleaning & Anomaly Imputation**
3. **Feature Engineering & Categorical Encoding**
4. **Statistical Feature Selection** (Pearson Correlation, Chi-Square $\chi^2$ Tests)
5. **Model Training & Comparative Evaluation** ($R^2$, Adjusted $R^2$, Error Metrics)

---

## Repository Structure

```tree
05-ML_Projects/
├── Classification/
│   └── Heart_Disease/
│       ├── Heart-Disease.ipynb    # Complete EDA, cleaning, scaling & correlation analysis
│       ├── heart.csv              # Heart failure prediction dataset (918 records)
│       └── README.md              # Detailed project documentation
├── Regresion/
│   ├── Ford_Car_Price/
│   │   ├── car_price.ipynb        # Used car price regression & encoding comparison
│   │   ├── ford.csv               # UK Ford used car market dataset (17,966 records)
│   │   └── README.md              # Detailed project documentation
│   └── Insurance/
│       ├── 01-insurance-project.ipynb # Medical charge prediction with statistical tests
│       ├── insurance.csv          # US health insurance cost dataset (1,338 records)
│       └── README.md              # Detailed project documentation
└── README.md                      # Repository overview & project index
```

---

## Projects Overview

### 1. [Classification: Heart Disease Prediction](file:///home/ishan/Downloads/01-project/05-ML_Projects/Classification/Heart_Disease/README.md)
* **Sub-folder**: [`Classification/Heart_Disease/`](file:///home/ishan/Downloads/01-project/05-ML_Projects/Classification/Heart_Disease/)
* **Notebook**: [`Heart-Disease.ipynb`](file:///home/ishan/Downloads/01-project/05-ML_Projects/Classification/Heart_Disease/Heart-Disease.ipynb)
* **Dataset**: [`heart.csv`](file:///home/ishan/Downloads/01-project/05-ML_Projects/Classification/Heart_Disease/heart.csv) (918 rows, 12 features)
* **Objective**: Predict presence of cardiovascular disease (`HeartDisease`: 0 or 1).
* **Key Techniques**:
  * Anomaly detection and biological zero-value imputation on `Cholesterol` and `RestingBP`.
  * Automated EDA with `sheryanalysis` alongside custom Seaborn visualisations (Violin plots, Box plots, Count plots).
  * Feature standardization using `StandardScaler` and dummy encoding.
  * Correlation screening with `scipy.stats.pearsonr`.
* **Top Correlates**: Flat ST Slope ($r = 0.554$), Exercise Angina ($r = 0.494$), Oldpeak ($r = 0.392$), Male Gender ($r = 0.305$).

---

### 2. [Regression: Ford Used Car Price Prediction](file:///home/ishan/Downloads/01-project/05-ML_Projects/Regresion/Ford_Car_Price/README.md)
* **Sub-folder**: [`Regresion/Ford_Car_Price/`](file:///home/ishan/Downloads/01-project/05-ML_Projects/Regresion/Ford_Car_Price/)
* **Notebook**: [`car_price.ipynb`](file:///home/ishan/Downloads/01-project/05-ML_Projects/Regresion/Ford_Car_Price/car_price.ipynb)
* **Dataset**: [`ford.csv`](file:///home/ishan/Downloads/01-project/05-ML_Projects/Regresion/Ford_Car_Price/ford.csv) (17,966 rows, 9 features)
* **Objective**: Predict used Ford vehicle selling price (`price` in GBP).
* **Key Experimentation**: Empirical comparison between **One-Hot Encoding** and **Label Encoding** for categorical features (`model`, `transmission`, `fuelType`).
* **Model**: Multiple Linear Regression (`sklearn.linear_model.LinearRegression`).
* **Results Comparison**:
  | Strategy | Features Processed | $R^2$ Score | Adjusted $R^2$ Score | Performance Summary |
  | :--- | :--- | :--- | :--- | :--- |
  | **One-Hot Encoding** | Dummy columns + Standardized numericals | **0.8397 (83.97%)** | **0.8387 (83.87%)** | 🏆 **Superior** (Preserves nominal variance) |
  | **Label Encoding** | Integer mapped + Scaled | 0.7310 (73.10%) | 0.7307 (73.07%) | ⚠️ Poor (Imposes artificial ordinality) |

---

### 3. [Regression: Medical Insurance Cost Prediction](file:///home/ishan/Downloads/01-project/05-ML_Projects/Regresion/Insurance/README.md)
* **Sub-folder**: [`Regresion/Insurance/`](file:///home/ishan/Downloads/01-project/05-ML_Projects/Regresion/Insurance/)
* **Notebook**: [`01-insurance-project.ipynb`](file:///home/ishan/Downloads/01-project/05-ML_Projects/Regresion/Insurance/01-insurance-project.ipynb)
* **Dataset**: [`insurance.csv`](file:///home/ishan/Downloads/01-project/05-ML_Projects/Regresion/Insurance/insurance.csv) (1,338 rows, 7 features)
* **Objective**: Predict medical healthcare charges billed to patients (`charges` in USD).
* **Key Techniques**:
  * Duplicate detection and dataset cleansing.
  * Feature engineering: Clinical BMI categorization (`Underweight`, `Normal`, `Overweight`, `Obese`).
  * Rigorous dual feature selection:
    * **Pearson Correlation** ($r$) for linear relationships (`is_smoker`: $r=0.787$, `age`: $r=0.298$).
    * **Chi-Square Test of Independence** ($\chi^2$) across binned charge quartiles ($p < 0.05$ threshold).
  * Feature scaling on continuous predictors (`age`, `bmi`, `children`).
* **Results**:
  * $R^2$ Score: **0.8041 (80.41%)**
  * Adjusted $R^2$ Score: **0.7988 (79.88%)**

---

## Tech Stack & Dependencies

The implementations rely on Python 3.10+ and the standard data science ecosystem:

| Library | Purpose |
| :--- | :--- |
| **[NumPy](https://numpy.org/)** | Multi-dimensional array processing and mathematical computations |
| **[Pandas](https://pandas.pydata.org/)** | Data ingestion, wrangling, transformation, and encoding |
| **[Matplotlib](https://matplotlib.org/)** | Low-level plotting and subplot grid design |
| **[Seaborn](https://seaborn.pydata.org/)** | Statistical visualizations (distributions, boxplots, heatmaps, violin plots) |
| **[Scikit-Learn](https://scikit-learn.org/)** | Data preprocessing (`StandardScaler`, `LabelEncoder`), modeling, and evaluation |
| **[SciPy](https://scipy.org/)** | Hypothesis testing and statistical metrics (`pearsonr`, `chi2_contingency`) |
| **[SheryAnalysis](https://pypi.org/project/sheryanalysis/)** | Automated dataset profiling and summary reporting |


---

## Summary of Core Insights

1. **Categorical Encoding Selection Matters**: For linear algorithms, Nominal features should be One-Hot Encoded (`pd.get_dummies(..., drop_first=True)`). Using `LabelEncoder` arbitrarily introduces distance/rank relations that hurt model fit (as proven in the Ford project: $83.97\%$ vs $73.10\%$).
2. **Domain-Specific Imputation**: Zero values in physiological metrics (like Blood Pressure or Cholesterol) are recording anomalies, not true zeroes. Imputing with conditional non-zero means prevents distribution corruption.
3. **Statistical Feature Selection**: Combining parametric tests (Pearson correlation) with non-parametric tests ($\chi^2$ test of independence against discretized targets) provides a strong mathematical basis for feature pruning without loss in predictive capability ($R^2 \approx \text{Adjusted } R^2$).
