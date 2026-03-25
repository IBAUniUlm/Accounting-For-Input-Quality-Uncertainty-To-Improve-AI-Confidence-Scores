# Uncertainty-Aware AI Evaluation Pipeline

This repository contains an evaluation pipeline to assess the impact of different missing value imputation methods on predictive models. Specifically, it compares four approaches:
1. **No Imputation** (letting the model, such as XGBoost, handle missing values internally)
2. **Mean/Mode Imputation** (simple statistical replacement)
3. **Probabilistic Sampling** (aggregating predictions across multiple MICE imputations)
4. **Single Imputation** (using the average evaluation metric of individual MICE imputations)

The pipeline is split into two independent parts: an R script for sophisticated Multiple Imputation by Chained Equations (MICE) using Random Forests, and a Python Jupyter Notebook for calculating classification metrics and calibration curves.

## Prerequisites

### 1. R Environment
To run the MICE imputation script, you need R installed along with the following packages:
- `mice`
- `ranger` (for Random Forest imputation)

**Installation in R:**
```R
install.packages(c("mice", "ranger"))
```

### 2. Python Environment
To run the evaluation notebook, you need Python 3.x and the following packages:
```bash
pip install pandas numpy scikit-learn matplotlib joblib jupyter scipy
```

## Recommended Folder Structure

Keep the files organized cleanly. Note that paths are highly customizable in the code, but this structure provides the easiest setup:

```text
Project_Folder/
├── code/
│   ├── MICE_imputation.R       # R script to generate missing value imputations
│   ├── Evaluation.ipynb        # Main Python notebook for evaluating predictions
│   └── utils.py                # Helper functions for probabilities, Accuracy, and ECE metrics
├── data/
│   ├── X_train.csv             # Full training features
│   ├── X_test.csv              # Full testing features (no missing values)
│   ├── y_test.csv              # Target labels for the test set
│   ├── X_test_nans_0.4.csv     # Test set with explicitly introduced NaNs
│   └── imputations/            # Folder where the R script saves imputed CSVs
├── model/
│   └── model.pkl               # Your pre-trained Joblib model
└── plots/                      # Automatically generated evaluation plots
```

## Step-by-Step Usage

### Step 1: Run MICE Imputations (R Script)
The file `MICE_imputation.R` uses Random Forests to estimate missing values. It combines the training data and the NaN-infused test data to ensure consistent structures.
1. Open `MICE_imputation.R`.
2. Update the user-defined paths at the top of the file:
   - `path_to_missing_data`: Point this to your test dataset containing missing values (e.g., `../data/X_test_nans.csv`).
   - `path_to_train_data`: Point this to your complete training dataset (e.g., `../data/X_train.csv`).
   - `path_results`: Point this to the output directory (e.g., `../data/imputations/`).
3. Set the desired number of imputations (`num_imputations`, default: 100).
4. Run the script. It will sequentially generate multiple CSV files (e.g., `round_1.csv` to `round_100.csv`) in the results directory.

### Step 2: Evaluate Models & Calibration (Python Notebook)
Once you have the imputed datasets, you can compare the four different data-handling methods.
1. Open `Evaluation.ipynb` in Jupyter Notebook/Lab.
2. In the **Configuration** cell, adjust the paths (`DATA_DIR`, `MODEL_DIR`, `IMPUTATIONS_DIR`, `PLOTS_DIR`) and filenames to match your local setup.
3. Configure your core parameters (`num_imputations`, `positive_class`).
4. Run all notebook cells sequentially.

### Output
The notebook will print the **Accuracy** and **Expected Calibration Error (ECE)** for each methodology. Finally, it generates and stores comparative calibration curve plots illustrating how reliably the models predict probabilities across the various missing value imputation strategies.
