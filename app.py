import os
import joblib
import pandas as pd

# 저장된 학습 파이프라인 불러오기 (4장 joblib 활용)
MODEL_PATH = "fdm_strength_model.joblib"

if not os.path.exists(MODEL_PATH):
  print(f"❌ '{MODEL_PATH}' 파일이 없습니다. 먼저 model.py를 실행해 주세요.")
  exit()

model = joblib.load(MODEL_PATH)


def build_input_df(
    layer_height,
    wall_thickness,
    infill_density,
    infill_pattern,
    nozzle_temp,
    bed_temp,
    print_speed,
    material,
    fan_speed,
):
  """사용자 입력값을 model.py와 동일한 파생변수를 포함한 DataFrame으로 변환"""
  data = {
      "layer_height": [layer_height],
      "wall_thickness": [wall_thickness],
      "infill_density": [infill_density],
      "infill_pattern": [infill_pattern],
      "nozzle_temperature": [nozzle_temp],
      "bed_temperature": [bed_temp],
      "print_speed": [print_speed],
      "material": [material],
      "fan_speed": [fan_speed],
      "temp_diff": [nozzle_temp - bed_temp],
      "wall_to_layer_ratio": [wall_thickness / layer_height],
      "infill_x_wall": [infill_density * wall_thickness],
  }
  return pd.DataFrame(data)


def get_slicer_inputs():
  """디자이너로부터 FDM 슬라이서 설정값을 입력받는 헬퍼 함수"""
  print("\n--- [FDM 슬라이서 출력 조건 입력] ---")
  print("(예시값 참고: 적층높이 0.1, 외벽 5, 인필 50, 패턴 grid/honeycomb)")
  layer_height = float(
      input("1. 적층 높이 layer_height (mm, 예: 0.02 ~ 0.2): ")
  )
  wall_thickness = float(
      input("2. 외벽 두께 wall_thickness (mm, 예: 1 ~ 10): ")
  )
  infill_density = float(
      input("3. 내부 채움 밀도 infill_density (%, 예: 10 ~ 90): ")
  )
  infill_pattern = (
      input("4. 내부 채움 패턴 (grid / honeycomb): ").strip().lower()
  )
  nozzle_temp = float(input("5. 노즐 온도 (°C, 예: 200 ~ 250): "))
  bed_temp = float(input("6. 베드 온도 (°C, 예: 60 ~ 80): "))
  print_speed = float(input("7. 출력 속도 (mm/s, 예: 40 ~ 120): "))
  material = input("8. 필라멘트 소재 (pla / abs): ").strip().lower()
  fan_speed = float(input("9. 쿨링 팬 속도 (%, 예: 0 ~ 100): "))

  return {
      "layer_height": layer_height,
      "wall_thickness": wall_thickness,
      "infill_density": infill_density,
      "infill_pattern": infill_pattern,
      "nozzle_temp": nozzle_temp,
      "bed_temp": bed_temp,
      "print_speed": print_speed,
      "material": material,
      "fan_speed": fan_speed,
  }


def feature_1_predict_strength():
  """[기능 1] 슬라이서 세팅 기반 목업 인장 강도 예측"""
  params = get_slicer_inputs()
  df_input = build_input_df(**params)
  pred_strength = model.predict(df_input)[0]

  print("\n==================================================")
  print("🛠️  [기능 1 결과] FDM 시제품 예상 인장 강도 분석")
  print("==================================================")
  print(f"• 소재 / 패턴   : {params['material'].upper()} / {params['infill_pattern']}")
  print(
      f"• 적층 / 외벽   : {params['layer_height']}mm / {params['wall_thickness']}mm"
  )
  print(f"• 인필 / 속도   : {params['infill_density']}% / {params['print_speed']}mm/s")
  print(f"👉 예측 인장 강도: {pred_strength:.2f} MPa")
  print("==================================================\n")
  return params, pred_strength


def feature_2_durability_diagnosis():
  """[기능 2] 기구 설계 용도별 내구성 등급 판정 및 안전율 진단"""
  params = get_slicer_inputs()
  target_strength = float(
      input("10. 설계 부품의 목표 요구 강도 (MPa, 예: 외관목업 15 / 스냅핏 25): ")
  )

  df_input = build_input_df(**params)
  pred_strength = model.predict(df_input)[0]
  safety_factor = pred_strength / target_strength if target_strength > 0 else 0

  print("\n==================================================")
  print("📐 [기능 2 결과] 제품디자인 기구 내구성 & 안전율 진단")
  print("==================================================")
  print(f"• 예측 인장 강도 : {pred_strength:.2f} MPa")
  print(f"• 목표 요구 강도 : {target_strength:.2f} MPa")
  print(f"• 설계 안전율(SF): {safety_factor:.2f} 배")

  if safety_factor >= 1.2:
    print("✅ 판정: [매우 안전] 실제 조립·구동 테스트 및 스냅핏 체결에 적합합니다.")
  elif safety_factor >= 1.0:
    print(
        "⚠️ 판정: [경계 수준] 기준은 충족하나 반복 하중 시 피로 파손 우려가 있습니다."
    )
    print("   💡 디자인 팁: 외벽 두께(wall_thickness)를 2mm 이상 높여보세요.")
  else:
    print(
        "🚨 판정: [파손 위험] 목표 강도에 미달합니다. 출력 전 슬라이서 세팅 수정이 필수입니다."
    )
    print(
        "   💡 디자인 팁: 인필 밀도를 70% 이상으로 올리거나 출력 속도를 낮춰 층간 결합력을 높이세요."
    )
  print("==================================================\n")


def feature_3_what_if_optimizer():
  """[기능 3] 강도 극대화 What-If 공정 최적화 시뮬레이션"""
  params = get_slicer_inputs()
  base_pred = model.predict(build_input_df(**params))[0]

  # 시나리오 1: 외벽 두께 +2mm 보강
  s1 = params.copy()
  s1["wall_thickness"] = min(10.0, params["wall_thickness"] + 2.0)
  pred_s1 = model.predict(build_input_df(**s1))[0]

  # 시나리오 2: 인필 밀도 80%로 상향
  s2 = params.copy()
  s2["infill_density"] = 80.0
  pred_s2 = model.predict(build_input_df(**s2))[0]

  # 시나리오 3: 소재 전환 (PLA <-> ABS)
  s3 = params.copy()
  s3["material"] = "abs" if params["material"] == "pla" else "pla"
  pred_s3 = model.predict(build_input_df(**s3))[0]

  print("\n==================================================")
  print("🔬 [기능 3 결과] 강도 개선 What-If 공정 시뮬레이션")
  print("==================================================")
  print(f"• 현재 기본 세팅 예측 강도             : {base_pred:.2f} MPa")
  print(
      f"• 옵션 A (외벽 두께 -> {s1['wall_thickness']}mm)       : {pred_s1:.2f} MPa ({pred_s1 - base_pred:+.2f} MPa)"
  )
  print(
      f"• 옵션 B (인필 밀도 -> 80.0%)        : {pred_s2:.2f} MPa ({pred_s2 - base_pred:+.2f} MPa)"
  )
  print(
      f"• 옵션 C (소재 변경 -> {s3['material'].upper()})          : {pred_s3:.2f} MPa ({pred_s3 - base_pred:+.2f} MPa)"
  )

  best_option = max(
      [("옵션 A (외벽 보강)", pred_s1), ("옵션 B (고밀도 인필)", pred_s2), ("옵션 C (소재 변경)", pred_s3)],
      key=lambda x: x[1],
  )
  print(
      f"\n🏆 추천 최적화 전략: '{best_option[0]}' 적용 시 최대 {best_option[1]:.2f} MPa 달성 가능!"
  )
  print("==================================================\n")


def main():
  while True:
    print("==================================================")
    print("🎨 제품디자이너를 위한 FDM 3D 프린팅 목업 강도 예측 SW")
    print("==================================================")
    print("1. 슬라이서 세팅 기반 목업 인장 강도(MPa) 예측")
    print("2. 기구 설계 용도별 내구성 등급 & 안전율 진단")
    print("3. 강도 극대화 What-If 공정 최적화 시뮬레이션")
    print("0. 프로그램 종료")
    choice = input("원하는 기능 번호를 선택하세요 (0~3): ").strip()

    if choice == "1":
      feature_1_predict_strength()
    elif choice == "2":
      feature_2_durability_diagnosis()
    elif choice == "3":
      feature_3_what_if_optimizer()
    elif choice == "0":
      print("프로그램을 종료합니다. 성공적인 프로토타이핑 되세요!")
      break
    else:
      print("⚠️ 0~3 사이의 번호를 입력해 주세요.\n")


if __name__ == "__main__":
  main()