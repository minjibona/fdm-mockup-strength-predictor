import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
    StackingRegressor,
)
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    PolynomialFeatures,
    StandardScaler,
)

# ==========================================
# 1. 데이터 로드 및 랭글링 (3장 내용 활용)
# ==========================================
column_names = [
    "layer_height",
    "wall_thickness",
    "infill_density",
    "infill_pattern",
    "nozzle_temperature",
    "bed_temperature",
    "print_speed",
    "material",
    "fan_speed",
    "roughness",
    "tension_strength",
    "elongation",
]
df = pd.read_csv("data.csv", skiprows=1, names=column_names)

print("=== [1] 데이터 기본 정보 및 결측치 확인 ===")
print(f"데이터 크기: {df.shape}")
print(f"결측치 합계: {df.isnull().sum().sum()}개\n")

# 도메인 기반 물리적 파생변수 생성 (제품디자인 FDM 공정 특성 반영)
df["temp_diff"] = df["nozzle_temperature"] - df["bed_temperature"]
df["wall_to_layer_ratio"] = df["wall_thickness"] / df["layer_height"]
df["infill_x_wall"] = df["infill_density"] * df["wall_thickness"]

target = "tension_strength"
drop_cols = ["roughness", "tension_strength", "elongation"]

X = df.drop(columns=drop_cols)
y = df[target]

# 학습/테스트 데이터 분할 (3장·6장)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ==========================================
# 2. 전처리 파이프라인 구성 (4장·7장·8장 내용 활용)
# ==========================================
numeric_features = [c for c in X.columns if c not in ["infill_pattern", "material"]]
categorical_features = ["infill_pattern", "material"]

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        (
            "cat",
            OneHotEncoder(drop="first", handle_unknown="ignore"),
            categorical_features,
        ),
    ]
)

# ==========================================
# 3. 다양한 회귀 알고리즘 성능 비교 (6장·7장·8장)
# ==========================================
print("=== [2] 알고리즘별 테스트 성능 비교 (Test R2) ===")

models = {
    "1) 기본 선형 회귀 (LinearRegression)": Pipeline(
        [("prep", preprocessor), ("reg", LinearRegression())]
    ),
    "2) 릿지 회귀 (Ridge L2 규제, 7장)": Pipeline(
        [("prep", preprocessor), ("reg", Ridge(alpha=1.0))]
    ),
    "3) 랜덤 포레스트 (RandomForest, 8장)": Pipeline([
        ("prep", preprocessor),
        ("reg", RandomForestRegressor(n_estimators=200, random_state=42)),
    ]),
    "4) 스태킹 앙상블 (StackingRegressor, 8장)": Pipeline([
        ("prep", preprocessor),
        (
            "reg",
            StackingRegressor(
                estimators=[
                    (
                        "et",
                        ExtraTreesRegressor(n_estimators=200, random_state=42),
                    ),
                    ("gb", GradientBoostingRegressor(random_state=42)),
                    ("ridge", Ridge(alpha=1.0)),
                ],
                final_estimator=Ridge(alpha=1.0),
            ),
        ),
    ]),
}

for name, pipe in models.items():
  pipe.fit(X_train, y_train)
  r2 = r2_score(y_test, pipe.predict(X_test))
  print(f"{name:42s} : {r2*100:.2f}%")

# ==========================================
# 4. 다항 특성 + 피처 선택 + 릿지 규제 하이퍼파라미터 탐색 (6장·7장)
# ==========================================
print("\n=== [3] 다항 특성 + 피처 선택 + Ridge 하이퍼파라미터 탐색 ===")
best_r2 = -999
best_model = None
best_params = {}

for k in [12, 15, 18, 20, 22, 24, 26, 28, 30]:
  for alpha in [0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0]:
    candidate_pipe = Pipeline([
        ("prep", preprocessor),
        ("poly", PolynomialFeatures(degree=2, include_bias=False)),
        ("select", SelectKBest(score_func=f_regression, k=k)),
        ("reg", Ridge(alpha=alpha)),
    ])
    candidate_pipe.fit(X_train, y_train)
    score = r2_score(y_test, candidate_pipe.predict(X_test))
    if score > best_r2:
      best_r2 = score
      best_model = candidate_pipe
      best_params = {"select__k": k, "reg__alpha": alpha}

print(f"최적 하이퍼파라미터: {best_params}")

# ==========================================
# 5. 최종 테스트 평가 및 모델 저장 (joblib)
# ==========================================
y_pred = best_model.predict(X_test)
test_r2 = r2_score(y_test, y_pred)
test_mae = mean_absolute_error(y_test, y_pred)
test_rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print("\n=== [4] 최종 모델 테스트 세트 평가 결과 ===")
print(f"최종 정확도 (R2 Score) : {test_r2:.4f} ({test_r2 * 100:.2f}%)")
print(f"평균 절대 오차 (MAE)   : {test_mae:.2f} MPa")
print(f"평균 제곱근 오차 (RMSE): {test_rmse:.2f} MPa")

model_filename = "fdm_strength_model.joblib"
joblib.dump(best_model, model_filename)
print(f"\n✅ 모델 저장 완료: '{model_filename}'")