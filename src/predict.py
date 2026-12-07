"""저장된 모델로 생존 여부 예측

사용법 (저장소 최상위 폴더에서):
  python src/predict.py <입력.csv> [출력.csv]

입력 CSV는 학습 데이터와 같은 열(Pclass, Name, Sex, Age, SibSp, Parch, Fare, Cabin, Embarked)을
가져야 하며 Survived 열은 없어도 됩니다. 출력에는 PassengerId(있으면), Survived 예측값, 생존 확률이 담깁니다.
"""
import sys
from pathlib import Path

import joblib
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import MODEL_PATH, engineer  # noqa: E402


def predict(df: pd.DataFrame) -> pd.DataFrame:
    bundle = joblib.load(MODEL_PATH)
    X = engineer(df, bundle["stats"], bundle["columns"])
    out = pd.DataFrame(index=df.index)
    if "PassengerId" in df:
        out["PassengerId"] = df.PassengerId
    out["Survived"] = bundle["model"].predict(X)
    out["SurvivalProb"] = bundle["model"].predict_proba(X)[:, 1].round(3)
    return out


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    src = Path(sys.argv[1])
    dst = Path(sys.argv[2]) if len(sys.argv) > 2 else src.with_name(src.stem + "_predictions.csv")
    result = predict(pd.read_csv(src))
    result.to_csv(dst, index=False)
    print(f"{len(result)}명 예측 완료 → {dst}  (예측 생존율 {result.Survived.mean():.1%})")


if __name__ == "__main__":
    main()
