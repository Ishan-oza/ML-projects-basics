# Ford Used Car Price Prediction

Regression project predicting the market prices of used Ford cars in the UK.

## Dataset

- **File**: `ford.csv`
- **Samples**: 17,966 records
- **Features**: `model`, `year`, `transmission`, `mileage`, `fuelType`, `tax`, `mpg`, `engineSize`
- **Target**: `price` (in GBP)

## Workflow

1. **Exploratory Data Analysis (EDA)**:
   - Analyzed relationships between vehicle price and key attributes (mileage decay, manufacturing year, engine displacement, transmission type).
2. **Encoding Comparison Experiment**:
   - Evaluated the impact of categorical encoding methods on Linear Regression performance.
   - **One-Hot Encoding**: One-hot encoded nominal variables (`model`, `transmission`, `fuelType`) and scaled numerical variables.
   - **Label Encoding**: Label encoded categorical variables and scaled all features.
3. **Model Results**:
   - **One-Hot Encoding**: R² = 83.97%, Adjusted R² = 83.87%
   - **Label Encoding**: R² = 73.10%, Adjusted R² = 73.07%

## Conclusion

One-Hot Encoding outperformed Label Encoding by ~10.8% in R² score because it avoids imposing an artificial ordinal ranking on unordered categorical categories.
