# ==========================================
# CALIFORNIA HOUSING PRICE PREDICTION
# Full Professional Pipeline (Single Script)
# Gradient Boosting + RandomizedSearchCV
# ==========================================

import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from scipy.stats import randint, uniform

# ------------------------------
# 1. LOAD DATA
# ------------------------------
df = pd.read_csv("housing.csv")

# ------------------------------
# 2. FEATURE ENGINEERING
# ------------------------------
df["rooms_per_household"] = df["total_rooms"] / df["households"]
df["bedrooms_per_room"] = df["total_bedrooms"] / df["total_rooms"]
df["population_per_household"] = df["population"] / df["households"]

# ------------------------------
# 3. SPLIT FEATURES & TARGET
# ------------------------------
X = df.drop("median_house_value", axis=1)
y = df["median_house_value"]

# ------------------------------
# 4. TRAIN-TEST SPLIT
# ------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ------------------------------
# 5. PREPROCESSING PIPELINE
# ------------------------------
num_features = X.select_dtypes(include=["float64", "int64"]).columns
cat_features = ["ocean_proximity"]

num_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

cat_pipeline = Pipeline([
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", num_pipeline, num_features),
    ("cat", cat_pipeline, cat_features)
])

# ------------------------------
# 6. FULL MODEL PIPELINE
# ------------------------------
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", GradientBoostingRegressor(random_state=42))
])

# ------------------------------
# 7. RANDOMIZED SEARCH (TUNING)
# ------------------------------
param_dist = {
    "model__n_estimators": randint(100, 400),
    "model__learning_rate": uniform(0.03, 0.2),
    "model__max_depth": randint(3, 8),
    "model__min_samples_split": randint(2, 10),
    "model__min_samples_leaf": randint(1, 5)
}

random_search = RandomizedSearchCV(
    pipeline,
    param_distributions=param_dist,
    n_iter=25,              # adjust if needed
    cv=3,
    scoring="neg_mean_squared_error",
    n_jobs=-1,
    random_state=42,
    verbose=2
)

print("🔧 Training & Tuning Model...")
random_search.fit(X_train, y_train)

best_model = random_search.best_estimator_

# ------------------------------
# 8. EVALUATION
# ------------------------------
y_pred = best_model.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n📊 Final Model Performance")
print("----------------------------")
print(f"RMSE: {rmse:.2f}")
print(f"MAE : {mae:.2f}")
print(f"R²  : {r2:.4f}")

# ------------------------------
# 9. SAVE MODEL
# ------------------------------
joblib.dump(best_model, "model.pkl")

print("\n✅ Model saved as model.pkl")