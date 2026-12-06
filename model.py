"""
NumPy House Price Regression

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - impute_nan_with_mean
def impute_nan_with_mean(X):
    """Replace every NaN in X with that column's nan-aware mean (all-NaN cols -> 0).

    Args:
        X: (N, F) array-like of floats, may contain NaN.

    Returns:
        (N, F) float ndarray with no NaNs.
    """
    # TODO: Replace every NaN with that column's nan-aware mean...
    X[np.isnan(X)] = np.nanmean(X, axis = 0)[np.where(np.isnan(X))[1]]
    X[np.isnan(X)] = 0.0
    return X

# Step 2 - compute_iqr_bounds
def compute_iqr_bounds(X, k=1.5):
    # TODO: Compute per-column lower/upper clip bounds using the IQR rule.
    q1 = np.nanpercentile(X, 25, axis = 0)
    q3 = np.nanpercentile(X, 75, axis = 0)

    iqr = q3 - q1 

    lower = q1 - k * iqr 
    upper = q3 + k * iqr 

    return (lower, upper)

# Step 3 - clip_columns
def clip_columns(X, lower, upper):
    # TODO: Clip every entry of a feature matrix to per-column lower/upper bounds.
    clip_matrix = np.copy(X)
    for i in range(clip_matrix.shape[1]):
        clip_matrix[np.where(clip_matrix[:, i] < lower[i]), i] = lower[i] 
        clip_matrix[np.where(clip_matrix[:, i] > upper[i]), i] = upper[i] 

    return clip_matrix

# Step 4 - make_ratio_feature
def make_ratio_feature(numerator, denominator, eps=1e-8):
    # TODO: Form a derived ratio feature from two 1-D arrays with safe division.
    return numerator / (denominator + eps)

# Step 5 - append_column
def append_column(X, col):
    # TODO: Horizontally append one 1-D feature column onto a design matrix.
    return np.column_stack((X, col))

# Step 6 - one_hot_encode
def one_hot_encode(labels):
    # TODO: Convert a 1-D array of categorical labels into a dense binary one-hot matrix.
    sorted_unique_list = np.unique(labels)

    n = labels.shape[0]
    c = sorted_unique_list.shape[0]

    one_hot_matrix = np.zeros((n, c))

    for i in range(n):
        one_hot_matrix[i, np.where(sorted_unique_list == labels[i])] = 1

    return one_hot_matrix

# Step 7 - fit_standardizer
def fit_standardizer(X):
    # TODO: Compute per-column mean and std used to standardize features...
    
    mean = np.mean(X, axis = 0)
    std = np.std(X, axis = 0)

    std[np.where(std == 0)] = 1.0

    return (mean, std)

# Step 8 - apply_standardizer
def apply_standardizer(X, mean, std):
    # TODO: Return the scaled matrix (X - mean) / std via broadcasting.
    
    scaled_matrix = (X - mean) / std 

    return scaled_matrix

# Step 9 - add_bias_column
def add_bias_column(X):
    # TODO: Prepend a column of ones to a 2-D feature matrix X...
    n = X.shape[0]
    add_column = np.ones(n)

    return np.column_stack((add_column, X))

# Step 10 - make_shuffled_indices
def make_shuffled_indices(n_samples, seed):
    # TODO: Create a reproducibly shuffled permutation of row indices.
    rng = np.random.RandomState(seed)
    random_idx = rng.permutation(n_samples)

    return random_idx

# Step 11 - partition_indices
def partition_indices(indices, train_ratio, val_ratio):
    # TODO: Split a shuffled index array into train, validation, and test index arrays.
    n = len(indices)

    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    n_test = n - n_train - n_val 

    train_idx = indices[:n_train]
    val_idx = indices[n_train:n_train + n_val]
    test_idx = indices[n_train + n_val:]

    return (train_idx, val_idx, test_idx)

# Step 12 - subset_xy
def subset_xy(X, y, indices):
    # TODO: Select the rows of X and y at the given indices.
    X_sub = X[indices]
    y_sub = y[indices]

    return (X_sub, y_sub)

# Step 13 - ols_fit
def ols_fit(X, y):
    # TODO: return the ordinary-least-squares weight vector for a linear model.
    A = X.T @ X

    b = X.T @ y

    theta = np.linalg.pinv(A) @ b 

    return theta

# Step 14 - ols_predict
def ols_predict(X, theta):
    # TODO: Predict continuous targets with a fitted linear model.
    return np.sum(X * theta, axis = 1)

# Step 15 - mean_absolute_error
def mean_absolute_error(y_true, y_pred):
    # TODO: return the mean absolute error between targets and predictions
    return np.mean(np.abs(y_pred - y_true))

# Step 16 - root_mean_squared_error
def root_mean_squared_error(y_true, y_pred):
    """Compute root mean squared error between targets and predictions.

    Args:
        y_true (np.ndarray): Ground-truth targets, shape (N,).
        y_pred (np.ndarray): Predicted targets, shape (N,).

    Returns:
        float: RMSE value.
    """
    # TODO: return the root mean squared error as a Python float
    return np.sqrt(np.mean((y_pred - y_true)**2))

# Step 17 - r_squared
def r_squared(y_true, y_pred):
    # TODO: Compute R^2 = 1 - SS_res/SS_tot (return 0.0 if SS_tot is 0)...
    y_tmean = np.mean(y_true)
    SS_tot = np.sum((y_true - y_tmean) ** 2)
    SS_res = np.sum((y_pred - y_true) ** 2)

    R_2 = 1 - SS_res/SS_tot if SS_tot != 0 else 0

    return R_2

# Step 18 - residual_summary
def residual_summary(y_true, y_pred):
    # TODO: Return a compact dict summarizing prediction residuals...
    r = y_true - y_pred 

    mean = np.mean(r) 
    std = np.std(r)
    median_abs = np.median(np.abs(r))

    residual_dic = {}
    residual_dic['mean'] = mean
    residual_dic['std'] = std
    residual_dic['median_abs'] = median_abs

    return residual_dic

# Step 19 - prepare_cleaned_features
def prepare_cleaned_features(X, iqr_k=1.5):
    """Impute NaNs then IQR-clip columns to produce a clean numeric matrix.

    Args:
        X: (N, F) array-like of floats, may contain NaN.
        iqr_k: IQR multiplier passed to compute_iqr_bounds (default 1.5).

    Returns:
        (N, F) float ndarray with no NaNs, columns clipped to IQR bounds.
    """
    # TODO: Produce a clean numeric matrix via impute then IQR clip
    
    X_imp = impute_nan_with_mean(X)
    lower, upper = compute_iqr_bounds(X_imp, iqr_k)
    cleaned_features = clip_columns(X_imp, lower, upper)

    return cleaned_features

# Step 20 - assemble_feature_matrix
import numpy as np
def assemble_feature_matrix(X_num, ratio_num_idx, ratio_den_idx, cat_labels=None):
    # TODO: build an extended feature matrix by appending a derived ratio...

    numerator = X_num[:, ratio_num_idx]
    denominator = X_num[:, ratio_den_idx]

    ratio = make_ratio_feature(numerator, denominator)
    ass_matrix = append_column(X_num, ratio)
    if cat_labels is not None:
        one_hot = one_hot_encode(cat_labels)
        ass_matrix = np.column_stack((ass_matrix, one_hot))

    return ass_matrix

# Step 21 - make_train_val_test
def make_train_val_test(X, y, train_ratio, val_ratio, seed):
    # TODO: Shuffle and materialize train/validation/test matrices from X and y...
    N = X.shape[0]
    random_indices = make_shuffled_indices(N, seed)

    train_indices, val_indices, test_indices = partition_indices(random_indices, train_ratio, val_ratio)

    X_train, y_train = subset_xy(X, y, train_indices)
    X_val, y_val = subset_xy(X, y, val_indices)
    X_test, y_test = subset_xy(X, y, test_indices)

    data_dic = {}
    data_dic['X_train'] = X_train
    data_dic['y_train'] = y_train
    data_dic['X_val'] = X_val
    data_dic['y_val'] = y_val
    data_dic['X_test'] = X_test
    data_dic['y_test'] = y_test

    return data_dic

# Step 22 - standardize_and_add_bias
def standardize_and_add_bias(splits):
    # TODO: Fit standardizer on train, transform all splits, prepend bias...
    X_train = splits['X_train']
    mean, std = fit_standardizer(X_train)
    X_train = apply_standardizer(X_train, mean, std)
    X_val = apply_standardizer(splits['X_val'], mean, std)
    X_test = apply_standardizer(splits['X_test'], mean, std)

    X_train = add_bias_column(X_train)
    X_val = add_bias_column(X_val)
    X_test = add_bias_column(X_test)

    std_splits = {}
    std_splits['X_train'] = X_train
    std_splits['y_train'] = splits['y_train']
    std_splits['X_val'] = X_val
    std_splits['y_val'] = splits['y_val']
    std_splits['X_test'] = X_test
    std_splits['y_test'] = splits['y_test']

    return (std_splits, mean, std)

# Step 23 - evaluate_predictions
def evaluate_predictions(y_true, y_pred):
    # TODO: Bundle MAE, RMSE, R^2, and residual summary into one metrics dict.
    mae = mean_absolute_error(y_true, y_pred)
    rmse = root_mean_squared_error(y_true, y_pred)
    r2 = r_squared(y_true, y_pred)
    res_sum = residual_summary(y_true, y_pred)

    eva_dict = {}

    eva_dict['mae'] = mae
    eva_dict['rmse'] = rmse
    eva_dict['r2'] = r2
    eva_dict['residual_summary'] = res_sum

    return eva_dict

# Step 24 - house_price_pipeline
def house_price_pipeline(X, y, ratio_num_idx, ratio_den_idx, cat_labels=None, train_ratio=0.7, val_ratio=0.15, seed=42, iqr_k=1.5):
    # TODO: Run full clean->featurize->split->standardize->OLS->evaluate pipeline...
    X_cleaned = prepare_cleaned_features(X, iqr_k)
    X_feat = assemble_feature_matrix(X_cleaned, ratio_num_idx, ratio_den_idx, cat_labels)

    data_dict = make_train_val_test(X_feat, y, train_ratio, val_ratio, seed)

    data_dict, _, _ = standardize_and_add_bias(data_dict)

    theta = ols_fit(data_dict['X_train'], data_dict['y_train'])

    y_test = data_dict['y_test']

    y_test_pred = ols_predict(data_dict['X_test'], theta)

    test_metrics = evaluate_predictions(y_test, y_test_pred)

    y_val_pred = ols_predict(data_dict['X_val'], theta)
    val_metrics = evaluate_predictions(data_dict['y_val'], y_val_pred)

    result_dict = {}

    result_dict['theta'] = theta
    result_dict['y_test'] = y_test
    result_dict['y_test_pred'] = y_test_pred
    result_dict['test_metrics'] = test_metrics
    result_dict['val_metrics'] = val_metrics

    return result_dict

