import optuna
import pandas as pd
import numpy as np
from optuna import create_study
from optuna.samplers import TPESampler
from optuna.pruners import MedianPruner, NopPruner
import xgboost as xgb
import seaborn as sns
from sklearn.metrics import log_loss
from functools import reduce

import matplotlib.pyplot as plt

import optunahub
import plotly
from plotly.io import show

mod = optunahub.load_module(package="samplers/catcma")

# Load titanic dataset as a pandas DataFrame
df = sns.load_dataset("titanic")
df = df.drop(columns=['alive'])

# split the dataset into training and testing sets
# (not necessary for Optuna, but good practice)
train_df = df.sample(frac=0.8, random_state=42)
test_df = df.drop(train_df.index)

# Define the objective function for Optuna
def objective(trial):

    params = {
        "verbosity": 0,
        "max_depth": trial.suggest_int("max_depth", 2, 5),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3),
        # "n_estimators": trial.suggest_int("n_estimators", 10, 100),
        # "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        # "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "gamma": trial.suggest_float("gamma", 0, 5),
        # "reg_alpha": trial.suggest_float("reg_alpha", 0, 5),
        "reg_lambda": trial.suggest_float("reg_lambda", 0, 5)
    }

    # Define hyperparameters to tune
    # Prepare data for training
    X = train_df.drop(columns=["survived"])
    y = train_df["survived"]

    # Convert categorical variables to numerical
    X = pd.get_dummies(X, drop_first=True)

    # Create DMatrix for XGBoost
    dtrain = xgb.DMatrix(X, label=y)

    # Evaluate the model using cross-validation
    cv_results = xgb.cv(
        params,
        dtrain,
        num_boost_round=1000,
        nfold=3,
        metrics="logloss",
        early_stopping_rounds=10,
        seed=42,
    )

    trial.set_user_attr('n_estimators', cv_results.shape[0])

    # Return the best error rate
    return cv_results["test-logloss-mean"].mean()

# Create a study object
study = create_study(
    direction="minimize",
    sampler=TPESampler(seed=42),
    pruner=MedianPruner(n_startup_trials=5, n_warmup_steps=10)
)

# Optimize the study
study.optimize(objective, n_trials=100)


# Print the best hyperparameters and the best score
print("Best hyperparameters:", study.best_params)
print("Best score:", study.best_value)

# train the final model with the best hyperparameters
best_params = study.best_params
best_params['n_estimators'] = study.best_trial.user_attrs['n_estimators']
final_model = xgb.XGBClassifier(**best_params)
X_train = pd.get_dummies(train_df.drop(columns=["survived"]), drop_first=True)
y_train = train_df["survived"]
final_model.fit(X_train, y_train)

# Evaluate the final model on the test set
X_test = pd.get_dummies(test_df.drop(columns=["survived"]), drop_first=True)
y_test = test_df["survived"]
y_pred = final_model.predict(X_test)
accuracy = (y_pred == y_test).mean()
print("Test accuracy:", accuracy)

log_loss_value = log_loss(y_test, final_model.predict_proba(X_test))
print("Log loss:", log_loss_value)

ll_best_hp = log_loss_value

# ========================= Feature Selection with Optuna =========================
def feature_selection_objective(trial):
    # Select features based on trial
    # selected_features = trial.suggest_categorical("features", list(X_train.columns))

    # Prepare data for training
    X = train_df.drop(columns=["survived"])
    y = train_df["survived"]

    # Convert categorical variables to numerical
    X = pd.get_dummies(X, drop_first=True)

    # Select True / False for each feature
    selected_features = [trial.suggest_categorical(name, [True, False]) for name in list(X.columns)]

    # List with names of selected features
    selected_feature_names = [name for name, selected in zip(list(X.columns), selected_features) if selected]

    # Prepare data with selected features
    X_selected = X[selected_feature_names]

    # Evaluate the model using cross-validation
    dtrain = xgb.DMatrix(X_selected, label=y_train)
    cv_results = xgb.cv(
        best_params,
        dtrain,
        num_boost_round=best_params["n_estimators"],
        nfold=3,
        metrics="logloss",
        early_stopping_rounds=10,
        seed=42
    )

    # Return the error rate
    accuracy = cv_results["test-logloss-mean"].mean()
    # print(f"Trial {trial.number}: Selected features: {selected_features}, Log loss: {accuracy}")

    # Minimize the error rate
    return accuracy

# Create a study for feature selection
feature_selection_study = create_study(
    direction="minimize",
    sampler=TPESampler(seed=42),
    pruner=MedianPruner(n_startup_trials=5, n_warmup_steps=10)
)

# Optimize the feature selection study
feature_selection_study.optimize(feature_selection_objective, n_trials=100)

# train the final model with the best hyperparameters
best_features = feature_selection_study.best_params
selected_features = [name for name, selected in best_features.items() if selected]
print("Best selected features:", selected_features)
final_model_features = xgb.XGBClassifier(**best_params)
X_train = pd.get_dummies(train_df.drop(columns=["survived"]), drop_first=True)[selected_features]
y_train = train_df["survived"]
final_model_features.fit(X_train, y_train)

# Evaluate the final model on the test set
X_test = pd.get_dummies(test_df.drop(columns=["survived"]), drop_first=True)[selected_features]
y_test = test_df["survived"]
y_pred = final_model_features.predict(X_test)
accuracy = (y_pred == y_test).mean()
print("Test accuracy:", accuracy)

log_loss_value = log_loss(y_test, final_model_features.predict_proba(X_test))
print("Log loss:", log_loss_value)

ll_best_feature = log_loss_value

# create a DataFrame with feature importances
feature_importances = pd.DataFrame({
    "feature": X_train.columns,
    "importance": final_model_features.feature_importances_
}).sort_values(by="importance", ascending=False)


# ================ Hyperparameter tuning and feature selection with Optuna ================
def hp_tuning_feature_selection_objective(trial):

    params = {
        "verbosity": 0,
        "max_depth": trial.suggest_int("max_depth", 2, 5),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3),
        # "n_estimators": trial.suggest_int("n_estimators", 10, 100),
        # "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        # "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "gamma": trial.suggest_float("gamma", 0, 5),
        # "reg_alpha": trial.suggest_float("reg_alpha", 0, 5),
        "reg_lambda": trial.suggest_float("reg_lambda", 0, 5)
    }

    # Prepare data for training
    X = train_df.drop(columns=["survived"])
    y = train_df["survived"]

    # Convert categorical variables to numerical
    X = pd.get_dummies(X, drop_first=True)

    # Select True / False for each feature
    selected_features = [trial.suggest_categorical(name, [True, False]) for name in list(X.columns)]

    # List with names of selected features
    selected_feature_names = [name for name, selected in zip(list(X.columns), selected_features) if selected]

    # Prepare data with selected features
    X_selected = X[selected_feature_names]

    # Create DMatrix for XGBoost
    dtrain = xgb.DMatrix(X_selected, label=y)

    # Evaluate the model using cross-validation
    cv_results = xgb.cv(
        params,
        dtrain,
        num_boost_round=1000,
        nfold=3,
        metrics="logloss",
        early_stopping_rounds=10,
        seed=42
    )

    trial.set_user_attr('n_estimators', cv_results.shape[0])

    # Return the best error rate
    return cv_results["test-logloss-mean"].mean()

# Create a study for hp tuning and feature selection
hp_tuning_feature_selection_study = create_study(
    direction="minimize",
    # sampler=TPESampler(seed=42),
    sampler=mod.CatCmaSampler(seed=42),
    pruner=MedianPruner(n_startup_trials=5, n_warmup_steps=10)
)

# We first try the model using all features
features = pd.get_dummies(test_df.drop(columns=["survived"]), drop_first=True).columns
default_features = {ft: True for ft in features}
hp_tuning_feature_selection_study.enqueue_trial(default_features)

# Optimize the feature selection study
hp_tuning_feature_selection_study.optimize(hp_tuning_feature_selection_objective, n_trials=100)

# train the final model with the best hyperparameters
best_params_features = hp_tuning_feature_selection_study.best_params
best_params = {k: v for k, v in best_params_features.items() if not isinstance(v, bool)}
best_params['n_estimators'] = hp_tuning_feature_selection_study.best_trial.user_attrs['n_estimators']
best_features = {k: v for k, v in best_params_features.items() if isinstance(v, bool)}
selected_features = [name for name, selected in best_features.items() if selected]
print("Best hyperparameters:", best_params)
print("Best selected features:", selected_features)

final_model_hp_features = xgb.XGBClassifier(**best_params)
X_train = pd.get_dummies(train_df.drop(columns=["survived"]), drop_first=True)[selected_features]
y_train = train_df["survived"]
final_model_hp_features.fit(X_train, y_train)

# Evaluate the final model on the test set
X_test = pd.get_dummies(test_df.drop(columns=["survived"]), drop_first=True)[selected_features]
y_test = test_df["survived"]
y_pred = final_model_hp_features.predict(X_test)
accuracy = (y_pred == y_test).mean()
print("Test accuracy:", accuracy)

log_loss_value = log_loss(y_test, final_model_hp_features.predict_proba(X_test))
print("Log loss:", log_loss_value)

ll_best_hp_feature = log_loss_value

# create a DataFrame with feature importances
feature_importances = pd.DataFrame({
    "feature": X_train.columns,
    "importance": final_model_hp_features.feature_importances_
}).sort_values(by="importance", ascending=False)

print(ll_best_hp)
print(ll_best_feature)
print(ll_best_hp_feature)

print(len(final_model_features.get_booster().feature_names))
print(len(final_model_hp_features.get_booster().feature_names))


# ================ Visualization ================

fig = optuna.visualization.plot_optimization_history(study)
show(fig)

fig = optuna.visualization.plot_optimization_history(hp_tuning_feature_selection_study)
show(fig)

# create a pandas dataframe from trial_params
def create_trial_features_df(study, trial_num):
    trial_params = study.trials[trial_num].params
    trial_params = {k: v for k, v in trial_params.items() if isinstance(v, bool)}
    """Create a pandas DataFrame from trial parameters."""
    trial_params_df = pd.DataFrame.from_dict(trial_params, orient='index', columns=[f'trial_{trial_num}']).reset_index()
    trial_params_df.columns = ['parameter', f'trial_{trial_num}']
    trial_params_df = trial_params_df.set_index('parameter')
    return trial_params_df

def create_trial_params_df(study, trial_num):
    trial_params = study.trials[trial_num].params
    trial_params = {k: v for k, v in trial_params.items() if not isinstance(v, bool)}
    """Create a pandas DataFrame from trial parameters."""
    trial_params_df = pd.DataFrame.from_dict(trial_params, orient='index', columns=[f'trial_{trial_num}']).reset_index()
    trial_params_df.columns = ['parameter', f'trial_{trial_num}']
    trial_params_df = trial_params_df.set_index('parameter')
    return trial_params_df

reduced_df = reduce(
    lambda left, right: left.join(right),
    [create_trial_features_df(feature_selection_study, trial_num) for trial_num in range(len(feature_selection_study.trials))]
)

sns.heatmap(reduced_df)

reduced_df = reduce(
    lambda left, right: left.join(right),
    [create_trial_features_df(hp_tuning_feature_selection_study, trial_num) for trial_num in range(len(feature_selection_study.trials))]
)

sns.heatmap(reduced_df)

reduced_df = reduce(
    lambda left, right: left.join(right),
    [create_trial_params_df(study, trial_num) for trial_num in range(len(feature_selection_study.trials))]
)

sns.heatmap(reduced_df.apply(lambda x: x / reduced_df.max(axis=1), axis=0))

reduced_df = reduce(
    lambda left, right: left.join(right),
    [create_trial_params_df(hp_tuning_feature_selection_study, trial_num) for trial_num in range(len(feature_selection_study.trials))]
)

sns.heatmap(reduced_df.apply(lambda x: x / reduced_df.max(axis=1), axis=0))



# ================ Experiments on number of trials ================

num_experiments_list = np.arange(50, 1000, 50)

# Create a study object
study = create_study(
    direction="minimize",
    sampler=TPESampler(seed=42),
    # pruner=MedianPruner(n_startup_trials=5, n_warmup_steps=10)
    pruner=NopPruner()
)
study.optimize(objective, n_trials=1000)

log_loss_results = []
for num_experiments in num_experiments_list:
    tmp_best_params = (
        study
        .trials[study.trials_dataframe().head(num_experiments).value.argmin()]
        .params
    )
    tmp_best_params['n_estimators'] = (
        study
        .trials[study.trials_dataframe().head(num_experiments).value.argmin()]
        .user_attrs['n_estimators']
    )

    final_model = xgb.XGBClassifier(**tmp_best_params)
    X_train = pd.get_dummies(train_df.drop(columns=["survived"]), drop_first=True)
    y_train = train_df["survived"]
    final_model.fit(X_train, y_train)

    # Evaluate the final model on the test set
    X_test = pd.get_dummies(test_df.drop(columns=["survived"]), drop_first=True)
    y_test = test_df["survived"]

    log_loss_value = log_loss(y_test, final_model.predict_proba(X_test))
    log_loss_results.append(log_loss_value)

# Create a study object

hp_tuning_feature_selection_study = create_study(
    direction="minimize",
    sampler=mod.CatCmaSampler(seed=42),
    # pruner=MedianPruner(n_startup_trials=5, n_warmup_steps=10)
    pruner=NopPruner()
)

# Optimize the feature selection study
hp_tuning_feature_selection_study.optimize(
    hp_tuning_feature_selection_objective, 
    n_trials=1000
    )

log_loss_results_hp_fs = []
for num_experiments in num_experiments_list:
    tmp_best_params_features = (
        hp_tuning_feature_selection_study
        .trials[
            hp_tuning_feature_selection_study.trials_dataframe().head(num_experiments).value.argmin()
            ]
        .params
    )
    tmp_best_params['n_estimators'] = (
        hp_tuning_feature_selection_study
        .trials[hp_tuning_feature_selection_study.trials_dataframe().head(num_experiments).value.argmin()]
        .user_attrs['n_estimators']
    )

    tmp_best_params = {k: v for k, v in tmp_best_params_features.items() if not isinstance(v, bool)}
    tmp_best_features = {k: v for k, v in tmp_best_params_features.items() if isinstance(v, bool)}
    tmp_selected_features = [name for name, selected in tmp_best_features.items() if selected]

    final_model = xgb.XGBClassifier(**tmp_best_params)
    X_train = pd.get_dummies(train_df.drop(columns=["survived"]), drop_first=True)[tmp_selected_features]
    y_train = train_df["survived"]
    final_model.fit(X_train, y_train)

    # Evaluate the final model on the test set
    X_test = pd.get_dummies(test_df.drop(columns=["survived"]), drop_first=True)[tmp_selected_features]
    y_test = test_df["survived"]

    log_loss_value = log_loss(y_test, final_model.predict_proba(X_test))
    log_loss_results_hp_fs.append(log_loss_value)


res_df = pd.DataFrame({
    "num_experiments": num_experiments_list,
    "log_loss_default": log_loss_results,
    "log_loss_hp_fs": log_loss_results_hp_fs
})

res_df.set_index("num_experiments").plot()


tmp_selected_features

num_experiments = 600
tmp_best_params_features = (
    hp_tuning_feature_selection_study
    .trials[
        hp_tuning_feature_selection_study.trials_dataframe().head(num_experiments).value.argmin()
        ]
    .params
)

tmp_best_params = {k: v for k, v in tmp_best_params_features.items() if not isinstance(v, bool)}
tmp_best_features = {k: v for k, v in tmp_best_params_features.items() if isinstance(v, bool)}
tmp_selected_features = [name for name, selected in tmp_best_features.items() if selected]


optuna_fanova = optuna.importance.FanovaImportanceEvaluator()
optuna_pedanova = optuna.importance.PedAnovaImportanceEvaluator()

ptuna_pedanova.evaluate(study)

pd.DataFrame({
    "hp": optuna_fanova.evaluate(study).keys(),
    "fanova": optuna_fanova.evaluate(study).values(),
}).set_index('hp').join(
    pd.DataFrame({
        "hp": optuna_pedanova.evaluate(study).keys(),
        "pedanova": optuna_pedanova.evaluate(study).values(),
    }).set_index('hp')
).plot.bar()
