import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

def load_split():
    df = pd.read_csv("data.csv")
    X, y = df.drop(columns="diagnosis"), df["diagnosis"]  # 1 = malignant
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)


def final_model():
    # scaler is inside the pipeline, so it only learns from training data
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))


if __name__ == "__main__":

    X_train, X_test, y_train, y_test = load_split()
    candidates = {
        "Logistic Regression": final_model(),
        "SVM": make_pipeline(StandardScaler(), SVC()),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    }
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    for name, clf in candidates.items():
        r = cross_validate(clf, X_train, y_train, cv=cv, scoring=["accuracy", "recall", "roc_auc"])
        print(name, {k[5:]: round(v.mean(), 3) for k, v in r.items() if k.startswith("test_")})

    model = final_model().fit(X_train, y_train)
    pred = model.predict(X_test)
    print(classification_report(y_test, pred, digits=3))
    print(confusion_matrix(y_test, pred))
    print("ROC-AUC", round(roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]), 3))
