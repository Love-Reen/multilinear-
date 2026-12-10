# Predicting Fuel Efficiency: Linear Regression & Multicollinearity

How well do a car's specifications predict its miles per gallon, and what goes wrong when those specifications are correlated with each other? This notebook works through simple and multiple linear regression on the Auto MPG dataset (392 cars, 1970–1982). It then diagnoses multicollinearity with VIF and compares three fixes.

![Weight vs mpg](images/simple_regression.png)

## Results

| Model | Predictors | R² |
|---|---|---|
| Simple | weight | 0.69 |
| Multiple | weight, horsepower, acceleration, displacement, cylinders | 0.71 |
| Reduced (multicollinearity removed) | weight, horsepower, acceleration | 0.71 |
| **Final** | reduced + model year + origin (one-hot) | **0.82** |

- **Weight dominates.** Every extra 1,000 lbs costs about 7.6 mpg (correlation −0.83).
- **The engine-size variables are highly collinear.** Displacement has a VIF of 19.5, and cylinders and weight are above 10. Adding them barely changes R², and their coefficients become insignificant. Dropping displacement and cylinders brings every VIF under 10 at no cost in fit.
- **Ridge and Lasso** (on standardised features) match OLS on the test set (R² about 0.65). Lasso drops acceleration entirely.
- **Newer and non-US cars are more efficient.** Each model year adds about 0.76 mpg. European cars get about 1.9 mpg more and Japanese cars about 2.3 mpg more than comparable US cars.
- The residuals show a slight curve and widening spread, so a log or 1/mpg transform is the natural next step.

| Correlations | Coefficients: OLS vs Ridge vs Lasso |
|---|---|
| ![Correlation heatmap](images/correlation_heatmap.png) | ![Coefficient comparison](images/coefficient_comparison.png) |

## Methods
`statsmodels` OLS (coefficients, p-values, confidence intervals), variance inflation factor, `scikit-learn` train/test split, `StandardScaler`, Ridge and Lasso, one-hot encoding with `pd.get_dummies` and residual diagnostics.

## Files
```
├── data/auto-mpg.csv                                   # 392 cars, 9 columns
├── notebooks/mpg_regression_multicollinearity.ipynb    # full analysis
└── images/                                             # charts used here
```

## Run
```bash
pip install pandas numpy matplotlib seaborn statsmodels scikit-learn jupyter
cd notebooks && jupyter notebook mpg_regression_multicollinearity.ipynb
```

## Author
**Doreen Wathimu Gitari**, Data Analyst · [GitHub](https://github.com/Love-Reen)
