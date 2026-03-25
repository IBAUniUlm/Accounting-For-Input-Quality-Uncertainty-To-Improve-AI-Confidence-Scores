library(mice)
library(ranger)

set.seed(0)

# ------------------------------------------------------------------
# User-defined paths
# ------------------------------------------------------------------
# Path to the test data containing missing values
path_to_missing_data <- ""   # e.g., "C:/data/X_test_missing.csv"

# Path to the complete training data
path_to_train_data <- ""     # e.g., "C:/data/X_train.csv"

# Directory where the imputed test datasets should be saved
path_results <- ""           # e.g., "C:/data/imputation_results"


# ------------------------------------------------------------------
# Imputation settings
# ------------------------------------------------------------------
num_imputations <- 100
max_iteration <- 10


# ------------------------------------------------------------------
# Load data
# ------------------------------------------------------------------
X_test <- read.csv(path_to_missing_data)
X_train <- read.csv(path_to_train_data)


# Remove a potential index column named "X"
# This column is sometimes created when exporting data frames from pandas
X_test <- X_test[, !(names(X_test) %in% "X"), drop = FALSE]
X_train <- X_train[, !(names(X_train) %in% "X"), drop = FALSE]


# ------------------------------------------------------------------
# Basic consistency check
# ------------------------------------------------------------------
# Ensure that training and test data have identical columns in the same order
if (!identical(names(X_test), names(X_train))) {
  stop("X_test and X_train must have identical column names in the same order.")
}


# ------------------------------------------------------------------
# Create output directory if it does not exist
# ------------------------------------------------------------------
if (!dir.exists(path_results)) {
  dir.create(path_results, recursive = TRUE)
}


# ------------------------------------------------------------------
# Combine test and training data for joint imputation
# ------------------------------------------------------------------
# The test data are placed first so they can easily be extracted again
data_combined <- rbind(X_test, X_train)


# ------------------------------------------------------------------
# Configure MICE to use random-forest imputation
# ------------------------------------------------------------------
meth <- make.method(data_combined)
pred <- make.predictorMatrix(data_combined)

# Apply random-forest imputation to all variables that require imputation
meth[meth != ""] <- "rf"

  
# ------------------------------------------------------------------
# Run multiple imputation
# ------------------------------------------------------------------
imp_data <- mice(
  data_combined,
  method = meth,
  predictorMatrix = pred,
  m = num_imputations,
  maxit = max_iteration,
  seed = 0
)


# ------------------------------------------------------------------
# Extract and save the imputed versions of the test data
# ------------------------------------------------------------------
for (i in 1:num_imputations) {
  df_impute <- complete(imp_data, i)[1:nrow(X_test), , drop = FALSE]
  
  write.csv(
    df_impute,
    file = file.path(path_results, paste0("round_", i, ".csv")),
    row.names = FALSE
  )
}

