# 제품디자이너를 위한 FDM 3D 프린팅 목업 강도 예측 & 시뮬레이터

FDM 방식 3D 프린터의 슬라이서 출력 조건을 입력받아 완성 시제품의 인장 강도(MPa)를 예측하고 내구성을 진단하는 머신러닝 기반 CLI 소프트웨어입니다.

## 모델 성능 (model.py)
* 데이터셋: Kaggle 3D Printer Dataset for Mechanical Engineers (data.csv)
* 예측 타겟: 인장 강도 (tension_strength, MPa)
* 최종 정확도 (R2 Score): 83.83%
* 평균 절대 오차 (MAE): 3.25 MPa

## 주요 기능 (app.py)
1. 슬라이서 세팅 기반 목업 인장 강도(MPa) 예측
2. 기구 설계 용도별 내구성 등급 및 안전율 진단
3. 강도 극대화 What-If 공정 최적화 시뮬레이션