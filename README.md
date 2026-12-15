# Concrete Compressive Strength Prediction and Mix Explorer

Predicting the compressive strength of concrete from its mix ingredients and age, then screening mix recipes that reach a strength target with less cement.

## Problem

Concrete strength depends non-linearly on ingredient proportions and curing age. Testing every mix is slow and costly, so a model that predicts strength can help narrow down candidate mixes. Cement is also the costly, CO2-heavy ingredient, so using less of it is attractive.

## Data

- **Concrete Compressive Strength dataset**, 1,030 samples, from I-Cheng Yeh (UCI Machine Learning Repository, CC BY 4.0). This project downloads a copy from GitHub (`fran-scala/QuHack4IA_VQNN-track`).
- **Inputs (kg per m3 unless noted):** cement, blast furnace slag, fly ash, water, superplasticizer, coarse aggregate, fine aggregate, age (days).
- **Target:** compressive strength (MPa).
- 25 duplicate rows were removed before modelling.
- Citation: Yeh, I-C. (1998). Modeling of strength of high performance concrete using artificial neural networks. *Cement and Concrete Research*, 28(12), 1797-1808.

## Method

1. Feature engineering: water/cement ratio, total binder (cement + slag + fly ash), and log of age.
2. 80/20 train/test split (fixed seed).
3. Compared Linear Regression, Random Forest and Gradient Boosting (5-fold CV plus test set; R2, MAE, RMSE).
4. Permutation importance for the best model.
5. Mix explorer: generated 50,000 random mixes inside the observed data ranges at 28 days, predicted their strength, and kept those predicted at 40 MPa or more with water/cement ratio of 0.6 or lower, then sorted by cement content.

## Results

| Model | CV R2 | Test R2 | MAE (MPa) | RMSE (MPa) |
|---|---|---|---|---|
| Linear Regression | 0.815 | 0.814 | 5.77 | 7.45 |
| Random Forest | 0.898 | 0.920 | 3.41 | 4.87 |
| Gradient Boosting | 0.916 | **0.936** | **3.19** | **4.37** |

Most important features (permutation importance): binder 0.223, water/cement ratio 0.215, log age 0.201, age 0.184, water 0.082.

In the mix explorer, 26,086 of 50,000 random mixes were predicted to reach at least 40 MPa; the lowest-cement candidates are saved in `results_p3/low_cement_candidates.csv`.

Charts in `results_p3/`: `parity.png`, `importance.png`.

## Key findings

- Engineered features (water/cement ratio, binder, log age) rank among the top drivers, which matches known concrete behaviour.
- Gradient Boosting reduced the average error by about 45% compared with linear regression.

## How to run

```bash
pip install -r requirements.txt
python p3_concrete_strength.py
```

Needs an internet connection. Run time is under a minute.

## Limitations

- The mix explorer is a model-based screening tool only. Randomly sampled mixes can sit at the edge of the data range where the model is least reliable, and some may be impractical to batch. Any candidate would need laboratory testing.
- Only 1,030 samples, with repeated measurements of similar mixes at different ages.
- Random split, no hyperparameter tuning, no prediction intervals.

## Possible extensions

Add cost and CO2 estimates per ingredient, constrain the search to practical ranges, and add prediction uncertainty (for example quantile regression).

## Tools

Python, pandas, NumPy, scikit-learn, matplotlib.

## Author

Rahul Pokala, B.E. Mechanical Engineering, BITS Pilani Hyderabad Campus