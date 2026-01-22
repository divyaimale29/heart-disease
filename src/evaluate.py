from sklearn.metrics import classification_report, roc_auc_score
from preprocess import load_and_preprocess
import joblib

X_train, X_test, y_train, y_test, _ = load_and_preprocess(
    "data/heart_disease_uci.csv"
)

model = joblib.load("models/final_model.pkl")

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

print(classification_report(y_test, y_pred))
print("ROC-AUC:", roc_auc_score(y_test, y_prob))
