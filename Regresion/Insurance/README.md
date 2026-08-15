# Medical Insurance Cost Prediction with Statistical Feature Selection

## Project Overview
Predicting medical healthcare costs is critical for insurance underwriting, actuarial risk assessment, and personalized health policy design. Healthcare expenditure is heavily skewed by lifestyle factors, chronic risk conditions, age, and geographical variation.

This project implements an end-to-end regression workflow on the **US Medical Insurance Dataset**, featuring:
* Deduplication and data wrangling
* Clinical BMI feature engineering (`Underweight`, `Normal`, `Overweight`, `Obese`)
* Dual **Statistical Feature Selection**: Pearson correlation & **Chi-Square ($\chi^2$) Hypothesis Testing** on binned target quartiles
* Multiple Linear Regression training and rigorous $R^2$ / Adjusted $R^2$ validation

* **Notebook**: [`01-insurance-project.ipynb`](file:///home/ishan/Downloads/01-project/05-ML_Projects/Regresion/Insurance/01-insurance-project.ipynb)
* **Dataset**: [`insurance.csv`](file:///home/ishan/Downloads/01-project/05-ML_Projects/Regresion/Insurance/insurance.csv)
* **Target Variable**: `charges` (Continuous: Individual medical costs billed in $ USD)

---

## Dataset Description

The original dataset comprises **1,338 records** across **7 features**:

| Feature Name | Type | Description | Values / Range |
| :--- | :--- | :--- | :--- |
| **`age`** | Numeric | Age of primary beneficiary | $18 - 64$ years |
| **`sex`** | Categorical | Gender of beneficiary | `male`, `female` |
| **`bmi`** | Numeric | Body mass index ($kg/m^2$) | $15.96 - 53.13$ |
| **`children`** | Numeric | Number of dependents covered | $0 - 5$ children |
| **`smoker`** | Categorical | Smoking status | `yes`, `no` |
| **`region`** | Categorical | US geographic residential zone | `northeast`, `southeast`, `southwest`, `northwest` |
| **`charges`** | Numeric (Target) | Billed medical insurance charges | $\$1,121.87 - \$63,770.43$ |

---

## Data Preprocessing & Feature Engineering

```mermaid
flowchart TD
    A["Raw Insurance Data (1,338 rows)"] --> B["Deduplication (1 duplicate removed -> 1,337 rows)"]
    B --> C["Binary Mapping: sex -> is_female, smoker -> is_smoker"]
    C --> D["BMI Categorization: Underweight, Normal, Overweight, Obese"]
    D --> E["One-Hot Encoding on Categorical Variables"]
    E --> F["StandardScaler on Continuous Predictors (age, bmi, children)"]
    F --> G1["Pearson Correlation Test"]
    F --> G2["Chi-Square (χ²) Contingency Test (α = 0.05)"]
    G1 & G2 --> H["Pruned Optimal Feature Set (7 Predictors)"]
    H --> I["Linear Regression Modeling"]
```

### 1. Data Cleaning & Binary Transformations
- **Deduplication**: Identified and removed 1 duplicate record, resulting in 1,337 clean observations.
- **Binary Mapping**:
  - `sex` $\rightarrow$ `is_female` (`male: 0`, `female: 1`)
  - `smoker` $\rightarrow$ `is_smoker` (`no: 0`, `yes: 1`)

### 2. Clinical BMI Categorization
Using World Health Organization (WHO) clinical thresholds, `bmi` was transformed into discrete risk categories:
* **Underweight**: $\text{BMI} < 18.5$
* **Normal**: $18.5 \le \text{BMI} < 24.9$
* **Overweight**: $25.0 \le \text{BMI} < 29.9$
* **Obese**: $\text{BMI} \ge 30.0$

### 3. Feature Standardization
Standardized continuous variables using `StandardScaler` to ensure zero mean and unit variance:
$$\text{Scaled } X = \frac{X - \mu}{\sigma} \quad \text{applied to } [\text{age, bmi, children}]$$

---

## 🔬 Statistical Feature Selection

To eliminate noisy predictors without arbitrary guessing, a two-tiered statistical evaluation was conducted:

### 1. Pearson Correlation Analysis
Linear association of each continuous and encoded indicator against `charges`:

| Feature | Pearson Correlation ($r$) | Risk Impact |
| :--- | :---: | :--- |
| **`is_smoker`** | **`+0.7872`** | 🚨 Primary cost driver by a massive margin |
| **`age`** | **`+0.2983`** | Steady continuous increase with aging |
| **`bmi_category_Obese`** | **`+0.2003`** | Elevated risk factor in obese segment |
| **`bmi`** | **`+0.1962`** | Moderate positive linear correlation |
| **`region_southeast`** | **`+0.0736`** | Highest regional cost baseline |
| **`children`** | **`+0.0679`** | Minor positive correlation |

### 2. Chi-Square ($\chi^2$) Test of Independence
Target `charges` was discretized into quartiles (`charges_bin` with $q=4$). A contingency table was evaluated against all categorical predictors at significance level $\alpha = 0.05$:

$$\chi^2 = \sum \frac{(O - E)^2}{E}$$

| Categorical Feature | $\chi^2$ Statistic | $p$-value | Decision ($\alpha = 0.05$) |
| :--- | :---: | :---: | :--- |
| **`is_smoker`** | **`848.22`** | **`< 0.0001`** | ✅ Reject Null $\rightarrow$ **Keep Feature** |
| **`region_southeast`** | **`15.998`** | **`0.0011`** | ✅ Reject Null $\rightarrow$ **Keep Feature** |
| **`is_female`** | **`10.259`** | **`0.0165`** | ✅ Reject Null $\rightarrow$ **Keep Feature** |
| **`bmi_category_Obese`** | **`8.516`** | **`0.0365`** | ✅ Reject Null $\rightarrow$ **Keep Feature** |
| `region_southwest` | `5.092` | `0.1652` | ❌ Fail to Reject Null $\rightarrow$ *Drop* |
| `region_northwest` | `3.489` | `0.3222` | ❌ Fail to Reject Null $\rightarrow$ *Drop* |
| `bmi_category_Normal` | `2.841` | `0.4168` | ❌ Fail to Reject Null $\rightarrow$ *Drop* |
| `bmi_category_Overweight` | `1.720` | `0.6324` | ❌ Fail to Reject Null $\rightarrow$ *Drop* |

### Final Selected Predictor Matrix:
$$\mathbf{X} = [\text{age, is\_female, bmi, children, is\_smoker, region\_southeast, bmi\_category\_Obese}]$$

---

## Model Training & Evaluation

The pruned dataset was split into **$80\%$ training** and **$20\%$ testing** sets (`test_size=0.20`, `random_state=42`) and fitted to a Multiple Linear Regression model:

* **$R^2$ Score (Coefficient of Determination)**:
  $$R^2 = 1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y})^2} = \mathbf{0.80407 \ (80.41\%)}$$

* **Adjusted $R^2$ Score**:
  $$\text{Adjusted } R^2 = 1 - \left[ \frac{(1 - R^2)(n - 1)}{n - p - 1} \right] = \mathbf{0.79880 \ (79.88\%)}$$
  *(where $n = 268$ test rows, $p = 7$ features)*

### Key Takeaway:
The close agreement between $R^2$ ($80.41\%$) and Adjusted $R^2$ ($79.88\%$) confirms that the selected feature space is free from redundant multicollinearity and generalizes robustly without overfitting.

---

