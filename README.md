# 타이타닉 생존 예측

타이타닉 탑승객 데이터(891명)로 생존 여부와 관련된 변수를 분석하고, 생존 예측 모델을 학습한 연습 프로젝트입니다.

## 결과 요약

### 생존과 가장 관련 깊은 변수 Top 3

| 순위 | 변수 | 상관계수 r | 근거 |
|---|---|---|---|
| 1 | 성별 | +0.543 | 여성 생존율 74.2%, 남성 18.9% · χ² p = 3.7×10⁻⁵⁹ · Cramér's V 0.543 |
| 2 | 객실 등급 | −0.338 | 1등급 63.0% → 3등급 24.2% · χ² p = 4.5×10⁻²³ · 성별을 통제해도 차이 유지 |
| 3 | 운임(로그) | +0.330 | 운임 상위 20% 64.2%, 최저 구간 20.1% · 단, 객실 등급과 강하게 겹침(r −0.661) |

- r은 생존(1)·사망(0)과 각 변수의 피어슨 상관계수(점이연 상관)입니다. 상관은 인과를 뜻하지 않습니다.
- 운임은 분포가 크게 치우쳐 있어(최대 £512) 로그 변환 후 계산했습니다. 원래 값으로는 r = +0.257이며, 이 경우 4위인 "객실 번호 기록 여부"(r +0.317)가 3위가 됩니다.
- 이름에서 뽑은 호칭(Mr 등)은 r이 가장 크지만(−0.549) 성별·나이 정보를 거의 그대로 담고 있어 순위에서 뺐습니다.

### 모델 성능 (5-fold 층화 교차검증)

| 모델 | 정확도 | ROC AUC | F1 |
|---|---|---|---|
| 기준선 (여성이면 생존으로 예측) | 78.7% | – | – |
| 로지스틱 회귀 | 82.8% ± 0.9 | 0.876 | 0.772 |
| 랜덤 포레스트 | 83.4% ± 1.0 | 0.877 | 0.771 |
| **그래디언트 부스팅** (저장된 모델) | **83.8% ± 1.6** | 0.879 | 0.775 |

예측에 가장 크게 기여한 피처는 호칭 Mr 여부, 성별, 운임, 객실 등급, 나이 순입니다(랜덤 포레스트 중요도 기준). 자세한 수치는 [reports/model_results.json](reports/model_results.json)에 있습니다.

## 탐색적 분석 (EDA)

6개 가설을 세워 검증했습니다. `python src/eda.py`로 다시 실행할 수 있습니다.

| 가설 | 판정 | 핵심 근거 | 차트 |
|---|---|---|---|
| H1 여성의 생존율이 더 높다 | ✅ | 여성 74.2% vs 남성 18.9% | [h1_sex](data/eda_charts/h1_sex.png) |
| H2 상위 등급일수록 생존율이 높다 (성별 통제) | ✅ | 여성 96.8%→50.0%, 남성 36.9%→13.5% (1→3등급) | [h2_class_by_sex](data/eda_charts/h2_class_by_sex.png) |
| H3 어린이가 우선 구조됐다 | △ | 남자아이 56.8% vs 성인 남성 17.3%, 여자아이는 성인 여성보다 낮음 | [h3_age](data/eda_charts/h3_age.png) |
| H4 소가족이 유리했다 | ✅/△ | 대가족(5+) 16.1%로 불리, 소가족 이점은 남성에서만 | [h4_family](data/eda_charts/h4_family.png) |
| H5 셰르부르 승선객이 더 많이 살았다 | △ | 55.4%지만 등급·성별 구성만으로 49.1% 기대 | [h5_embarked](data/eda_charts/h5_embarked.png) |
| H6 같은 등급 안에서도 운임이 높을수록 더 살았다 | ❌ | 1인당 운임으로 보면 세 등급 모두 유의하지 않음 | [h6_fare_within_class](data/eda_charts/h6_fare_within_class.png) |

추가로, 나이 결측(19.9%)은 무작위가 아니며(결측자 생존율 29.4%, 대부분 3등급) 운임(Fare)은 1인 요금이 아니라 티켓 1장(일행 전체)의 합계라는 점을 확인했습니다. 호칭·갑판별 생존율은 [x_title_deck](data/eda_charts/x_title_deck.png), 결측 현황은 [q_missing](data/eda_charts/q_missing.png)에 있습니다.

## 폴더 구조

```
├── data/
│   ├── titanic_train.csv       학습 데이터 (891명, 12개 열)
│   └── eda_charts/             EDA 차트 (src/eda.py가 생성)
├── src/
│   ├── eda.py                  6단계 EDA: 품질 진단, 파생변수, 가설 검증, 차트 저장
│   ├── train.py                피처 엔지니어링, 모델 비교, 최종 모델 저장
│   └── predict.py              저장된 모델로 새 데이터 예측
├── models/
│   └── titanic_model.joblib    학습된 그래디언트 부스팅 모델 + 전처리 값
├── reports/
│   └── model_results.json      교차검증 점수, 혼동행렬, 피처 중요도
└── requirements.txt
```

## 실행 방법

```bash
pip install -r requirements.txt

# 모델 학습 (models/, reports/ 결과물을 다시 만듦)
python src/train.py

# 새 데이터 예측: 학습 데이터와 같은 열 구성의 CSV (Survived 열은 없어도 됨)
python src/predict.py 입력.csv 출력.csv
```

예측 결과 CSV에는 `PassengerId`, `Survived`(0/1 예측값), `SurvivalProb`(생존 확률)가 담깁니다.

## 전처리와 피처

| 피처 | 만드는 방법 |
|---|---|
| Title | 이름에서 호칭 추출 (Mr, Mrs, Miss, Master, 그 외 Rare) |
| Age | 결측 177건을 호칭 × 객실 등급별 중앙값으로 채움, 결측 여부는 `AgeMissing`으로 따로 표시 |
| Embarked | 결측 2건을 최빈값(S)으로 채움 |
| HasCabin | 객실 번호 기록 여부 (원래 값은 77%가 결측) |
| FamilySize, IsAlone | SibSp + Parch + 1, 혼자 탑승 여부 |
| LogFare | log(1 + 운임) |
| IsChild | 12세 이하 여부 |

결측치를 채우는 값은 학습 데이터에서 계산해 모델 파일에 함께 저장하므로, 예측할 때도 같은 값이 쓰입니다.

## 참고

- 저장된 모델 파일은 scikit-learn 버전에 따라 열리지 않을 수 있습니다. `requirements.txt`의 버전을 쓰거나 `python src/train.py`로 다시 학습하세요.
- 데이터 출처: Kaggle "Titanic - Machine Learning from Disaster" 학습용 데이터.
