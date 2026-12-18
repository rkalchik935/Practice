# =============================================================================
# MATH6331 Group Project - Group F
# Predicting soil pH and carbon from Vis-NIR spectra (Countryside Survey data)
# =============================================================================

import os                                   # to check where the data file is

import numpy as np                          # for numbers and arrays
import pandas as pd                         # for tables
import matplotlib
matplotlib.use("Agg")                       # to save figures to files, no pop-up windows
import matplotlib.pyplot as plt             # for figures

from sklearn.cross_decomposition import PLSRegression    # for partial least squares
from sklearn.decomposition import PCA                    # for exploratory data analysis
from sklearn.dummy import DummyRegressor                 # for baseline
from sklearn.linear_model import LinearRegression, Ridge # for OLS and ridge regression
from sklearn.pipeline import make_pipeline               # to join "standardise" and "fit" together
from sklearn.preprocessing import StandardScaler         # gives each wavelength mean 0 and SD 1

SEED = 6331          # fixed so all methods get same folds
N_FOLDS = 10         # number of cross-validation folds
RUN_TEST = True      # Part 9 (test set). This was False until all models were final

# tuning values for each model
LAMBDAS = np.logspace(-5, 6, 45)      # ridge: 45 different penalties from 0.00001 to 1,000,000
COMPONENTS = np.arange(1, 21)         # PLS: 1, 2, ..., 20 components


# =============================================================================
# PART 1: Loading the data
# =============================================================================

# read the data file (should be in the same folder as this python file)
data = pd.read_csv("countryside.csv")

# split the data into training sqaures and test squares
train = data[data["split"] == "train"].reset_index(drop=True)
test = data[data["split"] == "test"].reset_index(drop=True)

# The first four columns are split, square, y_ph and y_carbon.
# Every column after that is the reflectance at one wavelength.
X = train.iloc[:, 4:].to_numpy()            # 339 rows, 2,151 columns
square = train["square"].to_numpy()         # which survey square each sample is from
ph = train["y_ph"].to_numpy()
carbon = train["y_carbon"].to_numpy()       # in g/kg

# Transform carbon to log carbon (see why in report)
log_carbon = np.log(carbon)

# storing the responses in a dictionary for fast looping
responses = {"pH": ph, "log carbon": log_carbon}

print("PART 1: DATA")
print("Training rows and wavelengths:", X.shape)
print("Training squares:", len(np.unique(square)))
print("Test rows:", len(test), " Test squares:", test["square"].nunique())


# =============================================================================
# PART 2: Exploratory Data Analysis
# =============================================================================

print("\nPART 2: Exploratory Data Analysis")

# Data quality: missing values, repeated rows and impossible values.
print("Missing values:", train.isna().sum().sum())
print("Duplicate rows:", train.duplicated().sum())
negative_columns = np.where((X < 0).any(axis=0))[0]      # columns with a value below 0
print("Wavelengths with negative reflectance:", 350 + negative_columns.min(),
      "to", 350 + negative_columns.max(), "nm")
print("Largest reflectance:", round(X.max(), 2))

# Simple summaries of the responses.
print(train[["y_ph", "y_carbon"]].describe().round(2))
print("Skewness of carbon:", round(train["y_carbon"].skew(), 2))
print("Skewness of log carbon:", round(pd.Series(log_carbon).skew(), 2))
print("Correlation of pH and log carbon:", round(np.corrcoef(ph, log_carbon)[0, 1], 2))

# Carbon outliers by the 1.5 x IQR rule (on the g/kg scale).
q1, q3 = np.percentile(carbon, [25, 75])                 # lower and upper quartiles
upper_limit = q3 + 1.5 * (q3 - q1)
print("Carbon outliers:", (carbon > upper_limit).sum())

# The peat cluster: samples at the very top of the carbon range.
peat_cluster = carbon > 450
print("Peat cluster:", peat_cluster.sum(), "samples from",
      len(np.unique(square[peat_cluster])), "squares, carbon",
      carbon[peat_cluster].min(), "to", carbon[peat_cluster].max())

# to see how similar samples from the same square are, we replce each 
# value by the squares mean and see how much of the total variance is left
for name, y in responses.items():
    square_means = pd.Series(y).groupby(square).transform("mean")
    print("Share of variance between squares,", name, ":",
          round(np.var(square_means) / np.var(y), 2))

# how similar are neignouring wavelnghts
neighbour_correlations = []
for j in range(X.shape[1] - 1):
    r = np.corrcoef(X[:, j], X[:, j + 1])[0, 1]          # wavelength j and the next one
    neighbour_correlations.append(r)
print("Smallest neighbour correlation:", round(min(neighbour_correlations), 3))

# How much of the variation in the spectra do 3 principal components hold?
pca = PCA(n_components=3).fit(X)
print("Variance held by 3 components:", round(pca.explained_variance_ratio_.sum(), 3))

# Figure 1: the two responses.
BLUE, RED, GREY = "#2a78d6", "#e34948", "#666666"        # colours used in all of the graphs
plt.rcParams.update({"font.size": 7,                    
                     "axes.titlesize": 7.5,
                     "axes.spines.top": False,           # no box around the plots
                     "axes.spines.right": False})

fig, ax = plt.subplots(1, 4, figsize=(6.3, 1.65))        # 4 small plots in one row
ax[0].hist(ph, bins=20, color=BLUE, edgecolor="white", linewidth=0.4)
ax[0].set(title="(a) pH", xlabel="pH", ylabel="samples")
ax[1].hist(carbon, bins=20, color=BLUE, edgecolor="white", linewidth=0.4)
ax[1].set(title="(b) carbon", xlabel="g/kg")
ax[2].hist(log_carbon, bins=20, color=BLUE, edgecolor="white", linewidth=0.4)
ax[2].set(title="(c) log carbon", xlabel="log(g/kg)")
ax[3].scatter(log_carbon, ph, s=5, color=BLUE, alpha=0.5, linewidths=0)
ax[3].set(title="(d) pH and log carbon", xlabel="log carbon", ylabel="pH")
fig.tight_layout(pad=0.4)
fig.savefig("figure1_responses.png", dpi=300)


# =============================================================================
# PART 3: Cross validation folds
# =============================================================================

# whole sqaures go into each fold, see report for why

squares = np.unique(square)                              # sort all 80 sqaure names
fold_numbers = np.arange(len(squares)) % N_FOLDS         # 0,1,...,9,0,1,...,9 (8 of each)
rng = np.random.default_rng(SEED)                        # random numbers with the fixed seed
fold_numbers = rng.permutation(fold_numbers)             # shuffle the fold numbers

fold_of_square = dict(zip(squares, fold_numbers))        # create a look-up table: square -> fold
fold = np.array([fold_of_square[s] for s in square])     # the fold of each training row

print("\nPART 3: FOLDS")
print("Rows in each fold:", np.bincount(fold))


# =============================================================================
# PART 4: motivation (OLS doesnt work)
# =============================================================================

def rmse(y, prediction):
    """Root mean squared error: the typical size of an error."""
    return np.sqrt(np.mean((y - prediction) ** 2))


print("\nPART 4: motivation (OLS)")
X_with_intercept = np.column_stack([np.ones(len(X)), X])     # add a column of 1s
print("Columns:", X_with_intercept.shape[1],
      " Rank:", np.linalg.matrix_rank(X_with_intercept))

#fit OLS for pH 2 times, one with the raw wavelengths and again with standardised (they give the same predictions)

raw_predictions = np.zeros(len(ph))
scaled_predictions = np.zeros(len(ph))
for k in range(N_FOLDS):
    fit_rows = fold != k                                 # the other nine folds
    new_rows = fold == k                                 # the fold to leave out
    ols_raw = LinearRegression().fit(X[fit_rows], ph[fit_rows])
    ols_scaled = make_pipeline(StandardScaler(), LinearRegression())
    ols_scaled.fit(X[fit_rows], ph[fit_rows])
    raw_predictions[new_rows] = ols_raw.predict(X[new_rows])
    scaled_predictions[new_rows] = ols_scaled.predict(X[new_rows])
    if k == 0:                                           # show the perfect fits once
        print("Training RMSE, raw:", rmse(ph[fit_rows], ols_raw.predict(X[fit_rows])),
              " scaled:", rmse(ph[fit_rows], ols_scaled.predict(X[fit_rows])))

gap = np.abs(raw_predictions - scaled_predictions)
print("Difference between the two on new squares: mean", round(gap.mean(), 2),
      " largest", round(gap.max(), 2), "pH units")
print("CV RMSE, raw:", round(rmse(ph, raw_predictions), 3),
      " scaled:", round(rmse(ph, scaled_predictions), 3))


# =============================================================================
# PART 5: models (and tuning)
# =============================================================================


def make_model(model_name, setting):
    """Create an unfitted model. 'setting' is lambda for ridge, M for PLS."""
    if model_name == "Baseline":
        # Intercept-only Gaussian model. Its MLE is the training mean (predicts mean for every sample)
        return DummyRegressor(strategy="mean")
    if model_name == "Ridge":
        # standardise wavelenths for ridge first (see report for why)
        return make_pipeline(StandardScaler(), Ridge(alpha=setting))
    if model_name == "PLS":
        # scale=False means centre each wavelength but dont standardise it,
        # because all wavelengths are already on the same reflectance scale.
        return PLSRegression(n_components=setting, scale=False)


def fit_and_predict(model_name, setting, X_fit, y_fit, X_new):
    """Fit a model to some rows, then predict some other rows."""
    model = make_model(model_name, setting)
    model.fit(X_fit, y_fit)
    return model.predict(X_new).ravel()                  # ravel: make it a plain 1D array


def cv_curve(model_name, settings, X_rows, y_rows, fold_rows):
    """Cross-validate every tuning value.

    Returns the mean squared error of each setting, and its standard error (SE).
    """
    folds = np.unique(fold_rows)                         # the folds in these rows
    squared_errors = np.zeros((len(y_rows), len(settings)))   # one column per setting
    for k in folds:
        fit_rows = fold_rows != k
        new_rows = fold_rows == k
        for j in range(len(settings)):
            prediction = fit_and_predict(model_name, settings[j], X_rows[fit_rows],
                                         y_rows[fit_rows], X_rows[new_rows])
            squared_errors[new_rows, j] = (y_rows[new_rows] - prediction) ** 2

    mse = squared_errors.mean(axis=0)                    # average over all the rows

    # The SE comes from how much the error changes from fold to fold.
    fold_mse = np.array([squared_errors[fold_rows == k].mean(axis=0) for k in folds])
    se = fold_mse.std(axis=0, ddof=1) / np.sqrt(len(folds))
    return mse, se


SETTINGS = {"Ridge": LAMBDAS, "PLS": COMPONENTS}         # values to try for each model


# The fitted baseline: its estimate is the training mean, and its spread is the SD.
# The SD is also the baseline's training RMSE, because it predicts the mean.
print("\nPART 5: THE BASELINE MODEL")
for name, y in responses.items():
    print(name, ": estimate =", round(y.mean(), 2), " SD =", round(np.std(y), 3))
print("Baseline carbon prediction:", round(np.exp(log_carbon.mean())), "g/kg")


# =============================================================================
# PART 6: choosing tuning values
# =============================================================================

print("\nPART 6: tuning values")
final_setting = {}
fig, ax = plt.subplots(1, 2, figsize=(6.3, 1.9))         # Figure 2: the ridge curves
plot_number = 0

for name, y in responses.items():
    final_setting[(name, "Baseline")] = None             # the baseline has nothing to tune

    for model_name in ["Ridge", "PLS"]:
        settings = SETTINGS[model_name]
        mse, se = cv_curve(model_name, settings, X, y, fold)
        best = np.argmin(mse)                            # position of the lowest CV error
        final_setting[(name, model_name)] = settings[best]
        print(name, model_name, ": chosen value =", round(float(settings[best]), 4),
              " CV RMSE =", round(np.sqrt(mse[best]), 3))

        if model_name == "Ridge":
            # The 1-SE rule: the largest lambda whose error is within one SE of
            # the minimum. (used for comparison by used min)
            within_one_se = np.where(mse <= mse[best] + se[best])[0]
            one_se = within_one_se.max()
            print("   lambda from the 1-SE rule:", round(settings[one_se], 1))

            # Effective degrees of freedom: d holds the singular values of the standardised X.
            d = np.linalg.svd(StandardScaler().fit_transform(X), compute_uv=False)
            df = np.sum(d ** 2 / (d ** 2 + settings[best]))
            print("   effective degrees of freedom:", round(df, 1))

            # Draw the response's CV curve.
            a = ax[plot_number]
            a.fill_between(settings, np.sqrt(np.maximum(mse - se, 0)), np.sqrt(mse + se),
                           color=BLUE, alpha=0.2, linewidth=0, label="±1 SE")
            a.plot(settings, np.sqrt(mse), color=BLUE, label="CV RMSE")
            a.axhline(np.std(y), color=GREY, linestyle=":", linewidth=1, label="baseline")
            a.axvline(settings[best], color=RED, linestyle="--", linewidth=1, label="minimum")
            a.axvline(settings[one_se], color=RED, linewidth=1, label="1-SE rule")
            a.set_xscale("log")                          # lambda covers a huge range
            a.set(title="Ridge: " + name, xlabel="λ (log scale)", ylabel="CV RMSE")
            plot_number = plot_number + 1

ax[0].legend(frameon=False, fontsize=6, loc="lower left")
fig.tight_layout(pad=0.4)
fig.savefig("figure2_ridge_curve.png", dpi=300)


# =============================================================================
# PART 7: comparing models with nested CV
# =============================================================================
#For each fold:
#   1. choose the setting using only the other nine folds,
#   2. refit on those nine folds,
#   3. predict the held-out fold.

print("\nPART 7: NESTED CV (this is the slow part)")
MODELS = ["Baseline", "Ridge", "PLS"]
cv_predictions = {}                                      # held-out predictions

for name, y in responses.items():
    for model_name in MODELS:
        predictions = np.zeros(len(y))
        chosen = []                                      # the setting chosen in each fold
        for k in range(N_FOLDS):
            fit_rows = fold != k
            new_rows = fold == k
            setting = None
            if model_name != "Baseline":                 # step 1: choose the setting
                settings = SETTINGS[model_name]
                mse, se = cv_curve(model_name, settings, X[fit_rows], y[fit_rows],
                                   fold[fit_rows])
                setting = settings[np.argmin(mse)]
                chosen.append(round(float(setting), 3))
            predictions[new_rows] = fit_and_predict(     # steps 2 and 3
                model_name, setting, X[fit_rows], y[fit_rows], X[new_rows])
        cv_predictions[(name, model_name)] = predictions
        print(name, model_name, "settings chosen in each fold:", chosen)


def rmse_by_fold(y, prediction):
    """The RMSE inside each fold, as an array of 10 numbers."""
    return np.array([rmse(y[fold == k], prediction[fold == k]) for k in range(N_FOLDS)])


def mean_and_se(values):
    """The mean of the 10 fold values, and its standard error."""
    return values.mean(), values.std(ddof=1) / np.sqrt(len(values))


table = []                                               # one row per model (report Table 1)
for name, y in responses.items():
    baseline_folds = rmse_by_fold(y, cv_predictions[(name, "Baseline")])
    for model_name in MODELS:
        prediction = cv_predictions[(name, model_name)]
        model_folds = rmse_by_fold(y, prediction)
        # Compare with the baseline fold by fold. Some folds are hard for every
        # model, and taking differences cancels that out.
        difference, difference_se = mean_and_se(model_folds - baseline_folds)
        table.append({"Response": name, "Model": model_name,
                      "CV RMSE": rmse(y, prediction),
                      "SE": mean_and_se(model_folds)[1],
                      "CV MAE": np.mean(np.abs(y - prediction)),
                      "CV R2": 1 - np.mean((y - prediction) ** 2) / np.var(y),
                      "Diff": difference, "Diff SE": difference_se})
print(pd.DataFrame(table).round(3).to_string(index=False))

# Is ridge different from PLS (negative = ridge is better)
for name, y in responses.items():
    difference, difference_se = mean_and_se(
        rmse_by_fold(y, cv_predictions[(name, "Ridge")])
        - rmse_by_fold(y, cv_predictions[(name, "PLS")]))
    print(name, ": ridge minus PLS =", round(difference, 3), " SE =", round(difference_se, 3))


# =============================================================================
# PART 8: errosr
# =============================================================================

print("\nPART 8: Errors")
for model_name in MODELS:
    ph_pred = cv_predictions[("pH", model_name)]
    carbon_pred = np.exp(cv_predictions[("log carbon", model_name)])     # back to g/kg
    print(model_name)
    print("   pH within 0.5 units:", round(100 * np.mean(np.abs(ph - ph_pred) < 0.5)), "%")
    print("   correct side of pH 5.5:",
          round(100 * np.mean((ph < 5.5) == (ph_pred < 5.5))), "%")
    print("   carbon MAE:", round(np.mean(np.abs(carbon - carbon_pred)), 1), "g/kg")
    print("   carbon predictions above the largest observed value:",
          (carbon_pred > carbon.max()).sum(), " highest:", round(carbon_pred.max()), "g/kg")

# ridge's pH predictions pulled towards the mean (positive = too high)
ridge_error = cv_predictions[("pH", "Ridge")] - ph
print("Ridge mean pH error: pH below 5.5:", round(ridge_error[ph < 5.5].mean(), 2),
      " pH 5.5 or above:", round(ridge_error[ph >= 5.5].mean(), 2))

# ridge worse for peat soils than for mineral soils
peat = carbon >= 400
ridge_log_carbon = cv_predictions[("log carbon", "Ridge")]
print("Ridge log carbon RMSE: peat", round(rmse(log_carbon[peat], ridge_log_carbon[peat]), 2),
      " mineral", round(rmse(log_carbon[~peat], ridge_log_carbon[~peat]), 2))

# Does the error come from whole squares being wrong, or from single samples?
for name, y in responses.items():
    errors = pd.Series(y - cv_predictions[(name, "Ridge")])
    square_error = errors.groupby(square).transform("mean")      # each square's average error
    share = np.sum(square_error ** 2) / np.sum(errors ** 2)
    worst = errors.abs().groupby(square).mean().max()            # the worst square
    print(name, ": share of squared error from whole squares:", round(share, 2),
          " worst square's mean error:", round(worst, 2))

# Figure 3: observed values against held-out predictions.
fig, ax = plt.subplots(1, 4, figsize=(6.3, 1.85))
plot_number = 0
for name, y in responses.items():
    for model_name in ["Ridge", "PLS"]:
        a = ax[plot_number]
        prediction = cv_predictions[(name, model_name)]
        a.scatter(prediction[~peat], y[~peat], s=5, color=BLUE, alpha=0.5, linewidths=0,
                  label="mineral")
        a.scatter(prediction[peat], y[peat], s=7, color=RED, alpha=0.6, linewidths=0,
                  marker="^", label="peat")
        ends = [min(y.min(), prediction.min()), max(y.max(), prediction.max())]
        a.plot(ends, ends, color="black", linestyle="--", linewidth=0.8)  # perfect prediction
        a.set(title=name + ": " + model_name, xlabel="predicted")
        plot_number = plot_number + 1
ax[0].set_ylabel("observed")
ax[0].legend(frameon=False, fontsize=6, loc="upper left", handletextpad=0.1, borderpad=0)
fig.tight_layout(pad=0.4)
fig.savefig("figure3_predictions.png", dpi=300)


# =============================================================================
# PART 9: test set
# =============================================================================
# each final model fitted to training rows and ran once against test set using those settings.

if RUN_TEST:
    print("\nPART 9: Test Set")
    X_test = test.iloc[:, 4:].to_numpy()
    test_responses = {"pH": test["y_ph"].to_numpy(),
                      "log carbon": np.log(test["y_carbon"].to_numpy())}
    test_table = []
    for name, y_test in test_responses.items():
        y = responses[name]                              # the training response
        for model_name in MODELS:
            prediction = fit_and_predict(model_name, final_setting[(name, model_name)],
                                         X, y, X_test)
            row = {"Response": name, "Model": model_name,
                   "Test RMSE": rmse(y_test, prediction),
                   "Test MAE": np.mean(np.abs(y_test - prediction))}
            if name == "log carbon":                     # also give the error in g/kg
                row["Test MAE g/kg"] = np.mean(np.abs(np.exp(y_test) - np.exp(prediction)))
            test_table.append(row)
    print(pd.DataFrame(test_table).round(3).to_string(index=False))
