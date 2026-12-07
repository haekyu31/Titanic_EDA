"""타이타닉 생존 예측: 피처 엔지니어링 + 모델 비교 (5-fold 교차검증) + 최종 모델 저장

실행 (저장소 최상위 폴더에서):  python src/train.py
결과:
  reports/model_results.json  모델별 교차검증 점수, 혼동행렬, 피처 중요도
  models/titanic_model.joblib 전체 학습 데이터로 다시 학습한 최고 성능 모델
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "titanic_train.csv"
MODEL_PATH = ROOT / "models" / "titanic_model.joblib"
REPORT_PATH = ROOT / "reports" / "model_results.json"
SEED = 42


def add_title(df: pd.DataFrame) -> pd.Series:
    """이름에서 호칭(Mr, Mrs, Miss, Master)을 뽑고 나머지는 Rare로 묶는다."""
    t = df.Name.str.extract(r",\s*([^.]+)\.")[0].str.strip()
    t = t.replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"})
    return t.where(t.isin(["Mr", "Miss", "Mrs", "Master"]), "Rare")


def fit_stats(df: pd.DataFrame) -> dict:
    """결측치를 채울 값을 학습 데이터에서만 계산해 둔다 (예측 시 그대로 재사용)."""
    d = df.assign(Title=add_title(df))
    by_tp = d.groupby(["Title", "Pclass"]).Age.median()
    return {
        "age_by_title_pclass": {f"{t}|{p}": float(v) for (t, p), v in by_tp.items()},
        "age_by_title": {t: float(v) for t, v in d.groupby("Title").Age.median().items()},
        "age_overall": float(d.Age.median()),
        "embarked_mode": d.Embarked.mode()[0],
        "fare_median": float(d.Fare.median()),
    }


def engineer(df: pd.DataFrame, stats: dict, columns: list | None = None) -> pd.DataFrame:
    d = df.copy()
    d["Title"] = add_title(d)
    # 나이 결측: 호칭+객실등급별 중앙값 → 호칭별 중앙값 → 전체 중앙값 순으로 채움
    d["AgeMissing"] = d.Age.isna().astype(int)
    fill = [
        stats["age_by_title_pclass"].get(f"{t}|{p}", stats["age_by_title"].get(t, stats["age_overall"]))
        for t, p in zip(d.Title, d.Pclass)
    ]
    d["Age"] = d.Age.fillna(pd.Series(fill, index=d.index))
    d["Embarked"] = d.Embarked.fillna(stats["embarked_mode"])
    d["Fare"] = d.Fare.fillna(stats["fare_median"])
    d["FamilySize"] = d.SibSp + d.Parch + 1
    d["IsAlone"] = (d.FamilySize == 1).astype(int)
    d["HasCabin"] = d.Cabin.notna().astype(int)
    d["LogFare"] = np.log1p(d.Fare)
    d["IsFemale"] = (d.Sex == "female").astype(int)
    d["IsChild"] = (d.Age <= 12).astype(int)
    X = pd.get_dummies(
        d[["Pclass", "IsFemale", "Age", "AgeMissing", "IsChild", "SibSp", "Parch",
           "FamilySize", "IsAlone", "HasCabin", "LogFare", "Title", "Embarked"]],
        columns=["Title", "Embarked"], dtype=int,
    )
    if columns is not None:  # 예측 데이터에 없는 더미 열은 0으로 맞춤
        X = X.reindex(columns=columns, fill_value=0)
    return X


def main():
    df = pd.read_csv(DATA)
    stats = fit_stats(df)
    X, y = engineer(df, stats), df.Survived
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

    models = {
        "로지스틱 회귀": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "랜덤 포레스트": RandomForestClassifier(400, max_depth=6, min_samples_leaf=2, random_state=SEED),
        "그래디언트 부스팅": GradientBoostingClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, random_state=SEED),
    }
    baseline = float(((df.Sex == "female").astype(int) == y).mean())
    results = {"기준선(여성=생존)": {"accuracy": baseline, "std": 0.0}}
    print(f"{'기준선(여성=생존)':12s} acc={baseline:.3f}")
    for name, m in models.items():
        s = cross_validate(m, X, y, cv=cv, scoring=["accuracy", "roc_auc", "f1"])
        results[name] = {
            "accuracy": float(s["test_accuracy"].mean()),
            "std": float(s["test_accuracy"].std()),
            "roc_auc": float(s["test_roc_auc"].mean()),
            "f1": float(s["test_f1"].mean()),
        }
        print(f"{name:12s} acc={results[name]['accuracy']:.3f}±{results[name]['std']:.3f} "
              f"auc={results[name]['roc_auc']:.3f} f1={results[name]['f1']:.3f}")

    best = max(models, key=lambda k: results[k]["accuracy"])
    cm = confusion_matrix(y, cross_val_predict(models[best], X, y, cv=cv)).tolist()

    rf = models["랜덤 포레스트"].fit(X, y)
    imp = sorted(zip(X.columns, rf.feature_importances_), key=lambda t: -t[1])

    # 최고 모델을 전체 데이터로 다시 학습해 저장
    final = models[best].fit(X, y)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({"model": final, "model_name": best, "stats": stats, "columns": list(X.columns)}, MODEL_PATH)

    REPORT_PATH.parent.mkdir(exist_ok=True)
    REPORT_PATH.write_text(json.dumps(
        {"scores": results, "best": best, "confusion_matrix": cm,
         "importance": [[f, float(v)] for f, v in imp]}, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n최고 모델: {best}  혼동행렬: {cm}")
    print(f"저장: {MODEL_PATH.relative_to(ROOT)}, {REPORT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
