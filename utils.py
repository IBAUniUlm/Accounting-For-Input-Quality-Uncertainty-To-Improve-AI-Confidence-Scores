import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.stats import mode
from sklearn.calibration import calibration_curve

def get_prediction_probabilities(model, X_test, y_test, true_class_col="true_class"):
    """
    Calculates the prediction probabilities for the given model and test data.
    
    Args:
        model: Trained model with a predict_proba method.
        X_test (pd.DataFrame): Test features.
        y_test (pd.Series or np.ndarray): True labels.
        true_class_col (str): Column name for true labels in the output.
        
    Returns:
        pd.DataFrame: A dataframe containing predicted probabilities for each class,
                      the predicted class, the majority class (same as predicted for single),
                      and the true class.
    """
    y_pred_probs = model.predict_proba(X_test)
    n_samples, n_classes = y_pred_probs.shape
    
    class_names = [f"class_{i}" for i in range(n_classes)]
    results = pd.DataFrame(y_pred_probs, columns=[f"pred_{c}" for c in class_names])
    
    results["predicted_class"] = np.argmax(y_pred_probs, axis=1)
    results["majority_class"] = results["predicted_class"]
    
    # Ensure y_test is a flat array
    y_test_array = np.array(y_test).ravel()
    results[true_class_col] = y_test_array
    
    return results

def get_mean_predictions(list_predictions,
                         id_col="ID",
                         true_col="true_class",
                         pred_col="predicted_class",
                         maj_col="majority_class",
                         class_prob_cols=None): 
    """
    Calculates the mean prediction probabilities across multiple imputation rounds (MICE).
    
    Args:
        list_predictions (list of pd.DataFrame): A list of prediction dataframes from each imputation.
        id_col (str): Optional ID column to ignore.
        true_col (str): Column containing the true class.
        pred_col (str): Column containing the predicted class.
        maj_col (str): Column containing the majority vote class.
        class_prob_cols (list of str, optional): Explicit list of probability columns. 
                                                 If None, inferred automatically.
                                                 
    Returns:
        pd.DataFrame: A dataframe containing averaged predicted probabilities,
                      the predicted class based on mean probabilities,
                      the majority voted class across imputations,
                      and the true class.
    """
    base_df = list_predictions[0].copy()
    if class_prob_cols is None:
        exclude_cols = {id_col, true_col, pred_col, maj_col}
        class_prob_cols = [c for c in base_df.columns if c not in exclude_cols]

    # Stack probabilities: (n_imputations, n_samples, n_classes)
    prob_arrays = [df[class_prob_cols].to_numpy() for df in list_predictions]
    stacked_probs = np.stack(prob_arrays, axis=0)
    
    # Mean across imputations: Shape (n_samples, n_classes)
    mean_probs = stacked_probs.mean(axis=0)
    
    # Build results DataFrame
    results = pd.DataFrame(mean_probs, columns=class_prob_cols)
    results["predicted_class"] = np.argmax(mean_probs, axis=1)
    
    # Majority Voting over predicted_class
    pred_arrays = [df[pred_col].to_numpy() for df in list_predictions]
    stacked_preds = np.stack(pred_arrays, axis=0)
    majority_class = mode(stacked_preds, axis=0, keepdims=False).mode
    results["majority_class"] = majority_class
    results[true_col] = base_df[true_col].values
    
    return results

def expected_calibration_error(y_true, y_prob, n_bins=15):
    """
    Calculates the Expected Calibration Error (ECE) for binary classification.
    
    Args:
        y_true (np.ndarray or pd.Series): Ground truth binary labels (0 or 1).
        y_prob (np.ndarray or pd.Series): Predicted probabilities for the positive class.
        n_bins (int): Number of bins to use for calibration.
        
    Returns:
        float: The expected calibration error.
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.digitize(y_prob, bins[1:-1], right=True)

    ece = 0.0
    n = len(y_prob)

    for b in range(n_bins):
        mask = bin_ids == b
        if np.any(mask):
            acc_bin = y_true[mask].mean()
            conf_bin = y_prob[mask].mean()
            ece += (mask.sum() / n) * abs(acc_bin - conf_bin)

    return ece

def plot_calibration_curve_with_hist(method_dfs, class_label, nbins=10, result_path=None, filename=None, title=None):
    """
    Plots the calibration curve and corresponding histograms for the given evaluation methods.
    
    Args:
        method_dfs (dict): Dictionary mapping method names to their prediction DataFrames.
        class_label (int/str): The positive class label to plot.
        nbins (int): Number of bins for the calibration curve and histograms.
        result_path (str): Optional path to save the plot.
        filename (str): Optional filename to save the plot (defaults to a dynamic name).
        title (str): Optional title for the main calibration curve plot.
    """
    title_fs, label_fs, tick_fs, legend_fs = 16, 15, 14, 14

    if len(method_dfs) != 4:
        raise ValueError("Exactly 4 methods are required to match the layout.")

    method_names = list(method_dfs.keys())
    colors = ["black", "black", "black", "#1f77b4"]
    markers = ["s", "*", "^", "o"]
    linestyles = ["dashdot", "dotted", "dashed", "solid"]
    labels = ["No imputation", "Mean/mode imputation", "Single imputation", "Probabilistic sampling"]

    fig = plt.figure(figsize=(9.5, 8))
    gs = gridspec.GridSpec(2, 4, height_ratios=[2.2, 1.2])
    ax0 = plt.subplot(gs[0, :])

    for i, method in enumerate(method_names):
        df = method_dfs[method].reset_index(drop=True)
        prob_col = f"pred_class_{class_label}"
        if prob_col not in df.columns:
            raise KeyError(f"Column '{prob_col}' missing in DataFrame '{method}'.")
            
        y_prob = df[prob_col].astype(float)
        y_true = (df["true_class"] == class_label).astype(int)

        valid = ~(y_prob.isna() | y_true.isna())
        y_prob, y_true = y_prob[valid], y_true[valid]

        frac_pos, mean_pred = calibration_curve(y_true, y_prob, n_bins=nbins, strategy="uniform")
        ax0.plot(mean_pred, frac_pos, marker=markers[i], linestyle=linestyles[i], linewidth=1.5, markersize=5, color=colors[i], label=labels[i])

    ax0.plot([0, 1], [0, 1], linestyle="--", color="black", linewidth=1, label="Perfect calibration")
    ax0.set_xlim(0, 1)
    ax0.set_ylim(0, 1.02)
    ax0.set_xlabel("Average predicted probability", fontsize=label_fs)
    ax0.set_ylabel("Fraction of positives", fontsize=label_fs)
    ax0.tick_params(axis="both", labelsize=tick_fs)
    if title is None: title = f"Calibration curve (one-vs-rest, class={class_label})"
    ax0.set_title(title, fontsize=title_fs)
    ax0.legend(frameon=False, fontsize=legend_fs)

    for i, method in enumerate(method_names):
        ax = plt.subplot(gs[1, i])
        df = method_dfs[method].reset_index(drop=True)
        y_prob = df[f"pred_class_{class_label}"].astype(float).dropna()
        ax.hist(y_prob, bins=nbins, range=(0, 1), color=colors[i], edgecolor="black")
        ax.set_title(labels[i], fontsize=label_fs)
        ax.set_xlabel("Predicted probability", fontsize=label_fs)
        ax.set_ylabel("Number of samples", fontsize=label_fs)
        ax.tick_params(axis="both", labelsize=tick_fs)
        ax.set_xlim(0, 1)

    plt.tight_layout()
    if result_path is not None:
        if filename is None: filename = f"calibration_class_{class_label}_bins_{nbins}.png"
        plt.savefig(os.path.join(result_path, filename), dpi=300, bbox_inches="tight")
    plt.show()
