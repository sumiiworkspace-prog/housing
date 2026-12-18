from pathlib import Path
import json
import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Housing.csv"
MODEL_PATH = BASE_DIR / "knn_housing_model.pkl"
STRUCTURE_PATH = BASE_DIR / "housing_structure.pkl"

TARGET = "price"

def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"{DATA_PATH.name} was not found. Put Housing.csv in the same folder as train_model.py."
        )

    data = pd.read_csv(DATA_PATH)
    if TARGET not in data.columns:
        raise ValueError(f"Target column '{TARGET}' is missing from Housing.csv.")

    data = data.dropna(subset=[TARGET]).copy()
    X = data.drop(columns=[TARGET])
    y = data[TARGET]

    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()

    preprocessing = ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), numeric_features),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )

    model = Pipeline(steps=[
        ("preprocessor", preprocessing),
        ("knn", KNeighborsRegressor(n_neighbors=5, weights="distance", p=2)),
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = mean_squared_error(y_test, predictions) ** 0.5
    r2 = r2_score(y_test, predictions)

    # Refit on all available rows before saving the final deployment model.
    model.fit(X, y)
    joblib.dump(model, MODEL_PATH)

    structure = {
        "target": TARGET,
        "features": X.columns.tolist(),
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "numeric_ranges": {
            col: {"min": float(X[col].min()), "max": float(X[col].max()),
                  "median": float(X[col].median())}
            for col in numeric_features
        },
        "categorical_options": {
            col: sorted(X[col].astype(str).unique().tolist())
            for col in categorical_features
        },
        "model": "KNeighborsRegressor",
        "n_neighbors": 5,
        "weights": "distance",
        "metrics": {"mae": float(mae), "rmse": float(rmse), "r2": float(r2)},
    }
    joblib.dump(structure, STRUCTURE_PATH)

    print("Training completed successfully.")
    print(f"Saved model: {MODEL_PATH.name}")
    print(f"Saved structure: {STRUCTURE_PATH.name}")
    print(f"MAE:  {mae:,.2f}")
    print(f"RMSE: {rmse:,.2f}")
    print(f"R²:   {r2:.4f}")

if __name__ == "__main__":
    main()
