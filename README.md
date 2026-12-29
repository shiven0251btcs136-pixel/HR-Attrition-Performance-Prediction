HR-Attrition-Performance-Prediction
Machine Learning project for employee attrition prediction and performance modelling

HR analytics | Who might leave and perform well next year?
Shiven Kumar · HCLTech machine learning capstone
The manufacturing client wants to prioritise voluntary retention conversations. The project combines a binary exit prediction with a forecast of next year's performance on a 0–100 scale. The accompanying brief describes a synthetic dataset, not actual personnel records.
Data and method
The original hr_attrition_performance.csv contains 5,566 rows and 27 columns. Removing 66 duplicates and 47 impossible age or commute records leaves 5,453 employees. The solution normalises pay, dates and categories, fills missing values, caps extreme pay and commute values, and adds relative time in role, tenure bands and an overtime interaction. Both outcomes and employee ID are excluded from predictors.
A shared stratified split reserves 1,090 employees for both tasks. Training rows determine imputation, caps and tenure bands. Scaling is fitted inside model pipelines. Cross-validation reuses the prepared matrix, so its results are approximate. The test set is also used for exploratory diagnostics. Validate on a fresh period before deployment.
Verified benchmarks
These figures were calculated independently with NumPy and pandas on the same split. The appendix reproduces them. The full Scikit-learn comparison has not yet run in the authoring environment. Running all cells refreshes the comparison below.
Model
Held-out results
Brief targets
Class-weighted logistic regression
Accuracy 84.59%, ROC-AUC 0.920, recall 84.31%, precision 55.84%, F1 67.19%
Meets 83% accuracy, 0.78 AUC and 60% recall
Linear regression
R² 0.450, RMSE 7.72, MAE 6.18
Meets RMSE ≤ 10.5 but misses R² ≥ 0.68
Retention priorities
Pay was the strongest linear exit predictor. Verify currency, pay bands and the date of measurement before acting on that relationship.
Attrition was 22.2% with overtime and 17.3% without. Pilot workload relief and compare exits against similar teams. Review stalled promotions next. Repeated manager changes showed no overall increase in attrition.
Job satisfaction, work–life balance and environment satisfaction led the linear performance forecast. More than half the score variation remains unexplained.
At an illustrative weighted risk score of 0.50 and forecast of 80, 68 test employees qualified and 29 actually met both outcomes. Weighted scores are not calibrated probabilities. Use this as a review queue only. Check fairness and obtain better performance data before allocating funds.
Run locally
Extract the folder, open a terminal inside it and run the following commands with Python 3.11 or 3.12.
python3 -m venv .venv
source .venv/bin/activate
python -m pip install jupyterlab "numpy<3" "pandas>=2.1,<3" "scikit-learn>=1.4,<1.8" matplotlib "seaborn>=0.13.2" joblib
python -m jupyter lab hr_ML_Project_SOLUTION.ipynb
Choose Run → Run All Cells. Keep the CSV beside the notebook. Q100 compares five classifier families, four regressor families, weighted and tuned variants and a soft vote. Training-fold F1 and R² select the models. Q100 updates the generated section below and saves two joblib files in ~/hr_capstone_models. They expect engineered features. The original question notebook and Word brief are unchanged.
