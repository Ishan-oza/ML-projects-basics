# Ford Used Car Price Prediction & Encoding Benchmark

## Project Overview
Predicting the market value of used automobiles is a classic multi-variable regression problem influenced by age, mileage, fuel efficiency, engine displacement, and brand model hierarchy. 

This project analyzes **17,966 used Ford vehicle listings** from the UK market and implements a head-to-head empirical comparison of **One-Hot Encoding vs. Label Encoding** to measure the impact of categorical representation on Linear Regression performance.

* **Notebook**: [`car_price.ipynb`](file:///home/ishan/Downloads/01-project/05-ML_Projects/Regresion/Ford_Car_Price/car_price.ipynb)
* **Dataset**: [`ford.csv`](file:///home/ishan/Downloads/01-project/05-ML_Projects/Regresion/Ford_Car_Price/ford.csv)
* **Target Variable**: `price` (Continuous: Vehicle selling price in £ GBP)

---

## Dataset Overview

The dataset contains **17,966 records** across **9 attributes**:

| Feature Name | Type | Description | Sample Values / Range |
| :--- | :--- | :--- | :--- |
| **`model`** | Categorical | Ford vehicle model | `Fiesta`, `Focus`, `Kuga`, `EcoSport`, `Mondeo`, `Mustang`, etc. |
| **`year`** | Numeric | Registration / manufacture year | $1996 - 2020$ (and recent models) |
| **`transmission`** | Categorical | Transmission gearbox type | `Manual`, `Automatic`, `Semi-Auto` |
| **`mileage`** | Numeric | Total distance driven in miles | $1 - 177,644$ miles |
| **`fuelType`** | Categorical | Engine propulsion fuel | `Petrol`, `Diesel`, `Hybrid`, `Electric`, `Other` |
| **`tax`** | Numeric | Annual road tax in £ GBP | $£0 - £580$ |
| **`mpg`** | Numeric | Fuel economy in miles per gallon | $20.8 - 201.8$ mpg |
| **`engineSize`** | Numeric | Engine displacement in litres | $0.0 - 5.0$ L |
| **`price`** | Numeric (Target) | Listing sale price in £ GBP | $£495 - £54,995$ |

---

## Exploratory Data Analysis (EDA)

Key statistical relationships identified during EDA:

1. **`mileage` vs. `price` (Scatter Plot)**: Distinct inverse exponential decay curve. Vehicles lose resale value rapidly in early mileage accumulation before stabilizing.
2. **`year` vs. `price` (Box Plot)**: Positive trend where newer registration years consistently command higher price brackets.
3. **`engineSize` vs. `price` (Box Plot)**: Higher displacement engines (e.g., $2.0\text{L}+, 5.0\text{L}$ Mustang variants) correlate with premium pricing.
4. **`transmission` vs. `price` (Box Plot)**: `Automatic` and `Semi-Auto` variants exhibit higher median prices than standard `Manual` gearboxes.
5. **`model` vs. `price` (Box Plot)**: SUVs and performance lines (`Mustang`, `Edge`, `Galaxy`) trade at major premiums compared to entry-level hatchbacks (`Ka+`, `Fiesta`).

---

## Experimental Study: One-Hot vs. Label Encoding

To study how categorical feature representation affects linear model hypothesis spaces, two pipelines were trained under identical splits ($67\%$ train, $33\%$ test, `random_state=42`):

```mermaid
graph TD
    A["Raw Data (X, y)"] --> B1["Pipeline A: One-Hot Encoding"]
    A --> B2["Pipeline B: Label Encoding"]
    
    B1 --> C1["pd.get_dummies(drop_first=True)"]
    C1 --> D1["StandardScaler on Numerical Features"]
    D1 --> E1["LinearRegression Model"]
    
    B2 --> C2["LabelEncoder on Nominal Columns"]
    C2 --> D2["StandardScaler on All Features"]
    D2 --> E2["LinearRegression Model"]
    
    E1 --> F1["R² = 83.97% | Adj R² = 83.87%"]
    E2 --> F2["R² = 73.10% | Adj R² = 73.07%"]
```

### Evaluation Metrics

The models were evaluated using the Coefficient of Determination ($R^2$) and Adjusted $R^2$:

$$\text{Adjusted } R^2 = 1 - \left[ \frac{(1 - R^2)(n - 1)}{n - p - 1} \right]$$

*where $n = \text{number of test samples} = 5,929$ and $p = \text{number of predictors}$.*

### Performance Comparison Table

| Pipeline Approach | Preprocessing Steps | Test $R^2$ Score | Test Adjusted $R^2$ | Performance Delta |
| :--- | :--- | :---: | :---: | :---: |
| **One-Hot Encoding** | `get_dummies(drop_first=True)` + `StandardScaler(['year', 'mileage', 'tax', 'mpg'])` | **`0.83966` (83.97%)** | **`0.83874` (83.87%)** | 🏆 **Baseline Winner (+10.87%)** |
| **Label Encoding** | `LabelEncoder()` + `StandardScaler(all columns)` | **`0.73102` (73.10%)** | **`0.73066` (73.07%)** | ⚠️ Sub-optimal fit |

---

## Key Architectural Takeaways

* **Why Label Encoding Failed**: Categorical attributes like `model` (Fiesta, Focus, Kuga) and `fuelType` (Petrol, Diesel, Hybrid) are strictly **nominal** with no inherent mathematical rank. Assigning arbitrary integers ($0, 1, 2, \dots$) forces the linear regression equation to assume false distance relationships ($\text{Kuga} = 2 \times \text{Focus}$), distorting weight optimization.
* **Why One-Hot Encoding Won**: Generating binary indicator columns allows the regression algorithm to estimate an independent coefficient (price premium or discount) for each specific model, fuel type, and transmission type.

---

