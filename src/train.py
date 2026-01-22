from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import joblib
from preprocess import load_and_preprocess

X_train, X_test, y_train, y_test, feature_names = load_and_preprocess(
    "data/heart_disease_uci.csv"
)

# Logistic Regression (numerically stable)
lr = LogisticRegression(
    max_iter=2000,
    solver="liblinear",
    class_weight="balanced"
)
lr.fit(X_train, y_train)

# Random Forest (final model)
rf = RandomForestClassifier(
    n_estimators=200,
    max_depth=6,
    random_state=42,
    class_weight="balanced"
)
rf.fit(X_train, y_train)

joblib.dump(rf, "models/final_model.pkl")
