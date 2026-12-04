# 운동기구 인식 모델 · 학습과 평가 기록

[프로젝트 소개와 앱 실행 예제](../README.md) · [모델 파일](#개발-단계와-모델-파일) · [실패 사례](#실제-사용에서-드러난-어려움) · [성능 비교](#성능-평가와-모델-선택)

## 개발 단계와 모델 파일

v1~v4는 해결하려던 문제에 따라 묶은 개발 단계입니다. 파일을 재현할 때는 **실험 날짜와 시작 가중치**를 함께 확인하세요. 예전 로그에는 11월 보강본과 회전 모델도 `v2`로 기록돼 있습니다. 기존 코드에서 참조하는 파일명과 폴더명은 그대로 사용합니다.

| 단계 | 실험 | 시작 가중치 | 모델과 기록 |
|---|---|---|---|
| v1 | 10월 31일 · 첫 26종 모델 | 24종 YOLO11n | [PyTorch](../SKKU_1398_Fitness_ML/04_exports_and_reports/equipment26_yolo11n_20261031T125943Z/best.pt) · [평가](../SKKU_1398_Fitness_ML/03_training_runs/equipment26_yolo11n_20261031T125943Z/test_metrics.json) |
| v2 | 11월 1일 · 메가맥스와 더블 트위스트 보강 | v1 | [PyTorch](../SKKU_1398_Fitness_ML/03_training_runs/equipment26_min100_retrain_20261101T020110Z/fit/weights/best.pt) · [원시 출력 TFLite](../SKKU_1398_Fitness_ML/04_exports_and_reports/equipment26_tflite_20261101T034127Z/equipment26_fp32.tflite) |
| v3 | 11월 24일 · 6종 보강 | v2 | [학습 코드·라벨·지표](../SKKU_1398_Fitness_ML/04_exports_and_reports/equipment26_min200_20261124/README.md) |
| **v3** | **11월 29일 · 같은 자료로 재학습** | v2 | **앱 권장** · [TFLite](../SKKU_1398_Fitness_ML/04_exports_and_reports/equipment26_min200_rebuild_20261129/model/equipment26_anysize.tflite) · [PyTorch](../SKKU_1398_Fitness_ML/04_exports_and_reports/equipment26_min200_rebuild_20261129/model/equipment26_min200.pt) |
| v4 | 사진과 정답 상자를 함께 회전해 학습 | v2 | [회전 모델](../SKKU_1398_Fitness_ML/04_exports_and_reports/equipment26_v2_recovery/model/equipment26_anysize.tflite) · [실험](../SKKU_1398_Fitness_ML/04_exports_and_reports/equipment26_v2_recovery/README.md) |
| v4 | 12월 4일 · 센터 사진과 부분 가림으로 분류층 조정 | 11월 29일 v3 | [센터 모델](../SKKU_1398_Fitness_ML/04_exports_and_reports/equipment26_center_448_20261204/model/equipment26_center_448.tflite) · [실험](../SKKU_1398_Fitness_ML/04_exports_and_reports/equipment26_center_448_20261204/README.md) |
| **v4** | **12월 5일 · 실물과 촬영 구도별로 기구 점수 보정** | 11월 29일 v3 | **현장 테스트용** · [TFLite](../SKKU_1398_Fitness_ML/04_exports_and_reports/equipment26_field_448_20261205/model/equipment26_field_448.tflite) · [실험](../SKKU_1398_Fitness_ML/04_exports_and_reports/equipment26_field_448_20261205/README.md) |
| **v4** | **12월 5일 · 위치가 맞은 오답만 골라 보정** | 11월 29일 v3 | **새 현장 테스트용** · [TFLite](../SKKU_1398_Fitness_ML/04_exports_and_reports/equipment26_field_448_20261205/model/equipment26_v4_selective_448.tflite) · [실험](../SKKU_1398_Fitness_ML/04_exports_and_reports/equipment26_field_448_20261205/SELECTIVE.md) |

**같은 이름의 파일에 주의하세요.** v3 권장본과 v4 회전 모델은 모두 `equipment26_anysize.tflite`입니다. 앱 권장본은 `equipment26_min200_rebuild_20261129` 폴더에 있습니다. [v2 TFLite](../SKKU_1398_Fitness_ML/04_exports_and_reports/equipment26_tflite_20261101T034127Z/input_output_spec.json)는 `float32 [1,3,640,640]`을 받아 `[1,30,8400]`을 반환하므로 v3의 `rank` 예제를 그대로 쓸 수 없습니다.

### 현장 사진을 언제 어떻게 썼나

v2 단계에서는 센터에서 찍은 사진으로 인식 결과를 점검했습니다. [11월 1일 학습 기록](../TRAINING_DATA.md#v1과-v2의-학습-데이터)에서 확인되는 추가 자료는 메가맥스와 더블 트위스트 사진 168장입니다. 이 중 159장이 학습, 4장이 검증, 5장이 테스트에 들어갔습니다. 이 수치를 센터 촬영본 수로 해석할 수는 없습니다.

센터 촬영본으로 모델을 직접 조정한 기록은 v4에 있습니다. 12월 4일에는 대표 사진 24장을, 12월 5일에는 기존 24장과 새 사진 20장을 썼습니다. 두 실험에서 선택한 기존 24장의 구성은 다릅니다. 사진을 평면에서 돌리는 실험과 실물을 다른 각도에서 찍는 실험도 구분했습니다.

## 데이터 구축과 라벨링

### 어떤 사진을 같은 종류로 묶었나

공개 데이터셋마다 기구 이름과 번호가 달랐습니다. 먼저 센터의 기구 목록을 기준으로 이름을 통일하고, 사진에서 **기구를 구별하는 구조가 실제로 보이는지** 확인했습니다.

| 검수할 때 마주친 문제 | 처리한 방법 |
|---|---|
| 리컴번트 바이크 후보에 업라이트 바이크가 섞임 | 좌석의 등받이와 페달 위치를 확인하고, 기종이 불분명한 사진은 보류했습니다. |
| 스미스 머신과 메가맥스의 골격이 비슷함 | 메가맥스는 가이드 레일을 따라 움직이는 바와 별도의 프리웨이트 랙 기능이 함께 보이는지 확인했습니다. |
| 상자가 사람만 감싸거나 기구 일부를 놓침 | 원본 위에 상자를 겹쳐 보고 경계를 고쳤습니다. 대상을 구분하기 어려우면 학습에서 제외했습니다. |
| 같은 제품 사진이 배경이나 색상만 달리해 반복됨 | 중복 후보를 묶어 검토하고, 확인된 중복이 학습·검증·테스트에 걸치지 않는지 검사했습니다. |

[원본 이름 대응표](../SKKU_1398_Fitness_ML/02_dataset/SKKU1398_equipment_v1/manifests/source_class_mapping.json) · [승인·보류·제외 사례](../SKKU_1398_Fitness_ML/02_dataset/SKKU1398_equipment_v1/reports/BUILD_RESULT_KO.txt) · [기구별 선별 기준](../SKKU_1398_Fitness_ML/03_training_runs/equipment26_min100_retrain_20261101T020110Z/selection_criteria_ko.txt) · [v2 분할 검사](evidence/v2-dataset-validation.json)

### 사진 한 장이 정답 라벨이 되는 과정

![레그 익스텐션 학습 사진과 동일 사진에 겹쳐 그린 정답 상자. 그림 아래에 YOLO 라벨 한 줄이 표시된다.](images/training-label.jpg)

왼쪽은 실제 학습 사진이고 오른쪽은 정답 상자를 겹친 모습입니다. 사진과 같은 이름의 텍스트 파일에 **기구 한 대당 한 줄**을 기록합니다.

```text
class_id  x_center  y_center  width  height
```

그림의 첫 값 `13`은 레그 익스텐션의 학습 번호입니다. 나머지는 상자의 중심과 크기를 사진 너비·높이로 나눈 값입니다. 외곽선으로 표시된 원본 라벨은 그 외곽선을 감싸는 사각형으로 바꿨습니다. 사진 안에 식별 가능한 대상이 여러 대면 각각 한 줄씩 씁니다. [픽셀 좌표를 라벨로 바꾸는 예제](LABELING_AND_TRAINING.md)

사진 출처는 xuejun-hong의 [gym-equipment v1](https://universe.roboflow.com/xuejun-hong/gym-equipment-iv6k9/dataset/1)입니다. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)에 따라 원본을 축소하고 오른쪽에 상자를 표시했습니다.

### 학습과 평가에 쓸 사진을 어떻게 나눴나

11월 29일 재제작본에는 **4,053장**을 사용했습니다. 학습용 3,644장으로 가중치를 조정하고, 검증용 204장으로 어느 시점에 저장한 가중치를 쓸지 골랐습니다. 내부 테스트 205장은 선택한 모델을 비교하는 데 썼습니다. 12월 센터 사진은 별도 실험으로 다뤘습니다.

<details>
<summary>26종의 사진 분포와 보강한 기구 보기</summary>

![11월 1일 학습 사진 수와 추가한 사진 수를 나눠 표시한 26종 분포. 보강한 여섯 종류는 각각 200장이 됐다.](images/class-distribution.svg)

[기구별 원자료와 버전별 수집 기록](../TRAINING_DATA.md)에서 초기 수집 후보와 실제 학습에 들어간 사진을 구분했습니다. 한 사진에 여러 종류가 있으면 각 종류에 한 번씩 집계하므로 막대의 합은 고유 사진 수와 다릅니다. 그래프의 랫풀다운은 센터 목록의 하이플라이에 대응합니다.

</details>

## 학습 과정

처음에는 [5종으로 학습과 예측을 시험](../SKKU_1398_Fitness_ML/01_notebooks/SKKU_1398_Colab_Project)했습니다. 이후 24종 모델에서 배운 가중치를 이용해 [26종 모델을 초기화](../SKKU_1398_Fitness_ML/03_training_runs/equipment26_yolo11n_20261031T125943Z/initialization.json)했습니다. 첫 26종 모델을 v1, 메가맥스와 더블 트위스트의 사진을 보강해 이어서 학습한 모델을 v2라고 부릅니다.

```mermaid
flowchart TD
    A["첫 26종 모델 · v1"] --> B["11월 1일 · v2"]
    B --> C["v3 · 11월 29일 재제작본"]
    B --> D["v4 · 회전 증강 후보"]
    C --> E["v4 · 12월 4일 · 센터 분류층 조정"]
    C --> F["v4 · 12월 5일 · 센터 점수 보정"]
```

화살표는 **어느 가중치에서 학습을 시작했는지** 나타냅니다. 11월 29일에는 11월 24일 실험과 같은 데이터 분할을 복원해 v2에서 다시 학습했습니다. 회전 증강 후보도 v2에서 별도로 출발했습니다. 헷갈리기 쉬운 기구를 더 자주 보여주기 위해 기존 학습 사진에서 26종을 모두 포함하도록 일부를 다시 골랐습니다.

### 사진으로 따라가는 v2 학습 과정

1. 사진과 라벨을 파일명으로 짝짓고, 학습·검증·테스트 폴더와 기구 번호를 [설정 파일](../SKKU_1398_Fitness_ML/03_training_runs/equipment26_min100_retrain_20261101T020110Z/data_train.yaml)에 기록했습니다.
2. 사진을 한 묶음씩 입력해 예측한 상자와 종류를 정답과 비교하고, 오차가 줄어들도록 가중치를 조정했습니다.
3. 학습 자료를 한 바퀴 돌 때마다 검증 사진으로 성능을 확인했습니다. v2는 50회째에 가장 좋은 검증 결과를 얻었고, 이후 20회 동안 개선되지 않아 종료했습니다. 테스트에는 50회째 저장한 가중치를 사용했습니다.

<details>
<summary>Colab 실행 로그와 학습 곡선 보기</summary>

![v2의 데이터 검사, 학습, 최적 가중치 평가 코드와 조기 종료 로그](images/training-code.png)

![v2 학습 회차에 따른 상자·분류 손실, 정밀도, 재현율과 mAP 변화](../SKKU_1398_Fitness_ML/03_training_runs/equipment26_min100_retrain_20261101T020110Z/fit/results.png)

손실 곡선은 정답과 예측의 오차가 학습에 따라 어떻게 바뀌는지 보여줍니다. 검증 곡선에서는 새 사진의 기구를 놓치거나 잘못 표시하는 일이 줄어드는지 함께 확인했습니다.

[학습 코드](../SKKU_1398_Fitness_ML/03_training_runs/equipment26_min100_retrain_20261101T020110Z/train_min100.py) · [실행 노트북](../SKKU_1398_Fitness_ML/01_notebooks/equipment26_min100_round1_20261101.ipynb) · [v1과 v2의 설정·로그](LABELING_AND_TRAINING.md)

</details>

## 실험을 바꾼 이유와 결과

| 출발점 | 바꾼 것 | 관찰과 다음 판단 |
|---|---|---|
| v1은 메가맥스의 테스트 사진이 없어 새 사진에서 인식되는지 알 수 없었습니다. | 메가맥스와 더블 트위스트의 학습 사진을 보강하고 메가맥스 평가 사진을 따로 확보했습니다. | v2부터 26종 모두 평가할 수 있게 됐습니다. 기구별 표본 수 차이는 남았습니다. |
| 일부 기구의 탐지 성능이 낮았습니다. | 6종의 학습 사진을 각각 200장까지 늘렸습니다. 기존 특징 추출 부분을 고정하고 탐지 부분을 다시 학습했습니다. | 펙토럴 플라이와 케이블 크로스오버는 좋아졌지만 체스트 프레스는 떨어졌습니다. 오답 사진에서 어떤 이름을 더 높게 매겼는지 살폈습니다. |
| 같은 기구도 사진 방향에 따라 이름이 바뀌었습니다. | 여러 방향으로 예측해 점수를 합치는 방법과, 학습 때 사진과 정답 상자를 함께 돌리는 방법을 시험했습니다. | 여러 방향의 점수를 합치면 검증 탐지 점수가 낮아졌습니다. 회전 증강 후보는 학습 때 방향을 바꾸고 예측은 원래 방향에서 한 번만 수행했습니다. |
| 센터 사진에는 제품 사진과 다른 배경과 가림이 있었습니다. | 센터 사진에 부분 가림과 밝기·크기 변화를 적용했습니다. 기존 사진도 함께 쓰고 분류층 두 개만 조정했습니다. | 기존 검증 사진에서 이름과 위치를 함께 맞힌 수가 감소했습니다. 센터 모델은 실험용으로 남겼습니다. |

추가한 516장 중 441장은 제품 페이지 사진이었습니다. 한 대만 선명하게 보이는 사진을 더 모으는 것과 혼잡한 센터에서 찍는 구도를 더 모으는 것은 서로 다른 선택입니다. **사진 출처만 바꾼 실험은 하지 않았기 때문에** 출처가 성능 하락의 원인인지는 알 수 없습니다.

[추가 사진의 출처와 라벨](../SKKU_1398_Fitness_ML/04_exports_and_reports/equipment26_min200_20261124/additions/sources.csv) · [6종 보강 전후 결과](../SKKU_1398_Fitness_ML/04_exports_and_reports/equipment26_min200_rebuild_20261129/README.md) · [회전 증강 코드](../SKKU_1398_Fitness_ML/04_exports_and_reports/equipment26_v2_recovery/code/train_rotations.py) · [센터 학습 방법](../SKKU_1398_Fitness_ML/04_exports_and_reports/equipment26_center_448_20261204/README.md)

## 실제 사용에서 드러난 어려움

### 위치는 맞았는데 왜 다른 기구 이름이 나왔을까?

11월 29일 모델의 내부 테스트에서 체스트 프레스의 정답 위치와 충분히 겹치는 예측만 골라 봤습니다. 그중 네 사진에서 가장 높은 점수를 받은 이름은 **숄더 프레스**였습니다. 상자를 정확히 그려도 사용자가 다른 기구의 안내를 받을 수 있는 사례입니다.

그래서 상자가 맞았는지와 함께, 같은 위치에서 어떤 이름이 앞섰는지 살폈습니다. 다음 학습 자료를 고를 때는 두 기구의 손잡이 높이와 레버 구조를 구분할 수 있는 측면 구도가 도움이 되는지 확인할 계획입니다. [정답과 예측을 대조한 기록](../SKKU_1398_Fitness_ML/04_exports_and_reports/equipment26_v2_recovery/metrics/matched_objects.csv)

### 사진을 돌리면 같은 벤치를 알아볼까?

싯업 벤치 한 장을 같은 모델에 두 번 입력했습니다. 원래 방향에서는 **하이퍼 익스텐션**, 180도 돌린 뒤에는 **싯업 벤치**가 첫 후보였습니다. 두 경우 모두 상자는 벤치와 거의 겹쳤습니다.

회전 증강 후보로 원본 사진을 다시 시험했을 때도 앱에서 싯업 벤치는 네 번째였습니다. 사진 방향이 결과를 바꿀 수 있다는 단서는 얻었지만, 회전 증강만으로 사용자가 처음 보는 이름까지 바로잡지는 못했습니다. 이 기구의 내부 테스트 사진은 한 장뿐입니다. [회전 전후 예측](../SKKU_1398_Fitness_ML/04_exports_and_reports/equipment26_v2_recovery/metrics/situp_rotation.json) · [앱 후보 순위](../SKKU_1398_Fitness_ML/04_exports_and_reports/equipment26_v2_recovery/metrics/situp_app.json)

### 앞뒤로 다른 기구가 보이면 무엇을 표시할까?

![다른 기구가 배경에 보이는 공개 테스트 사진. 왼쪽은 레그 익스텐션의 정답 상자, 오른쪽은 11월 1일 TFLite 모델의 예측 상자다.](images/test-prediction.jpg)

이 예시에서는 배경에 여러 기구가 있어도 앞쪽 레그 익스텐션을 찾았습니다. 그러나 **모델 점수가 높은 기구와 사용자가 궁금한 기구가 같은지는 점수만으로 알 수 없습니다.** 앱에서는 원하는 위치를 고른 뒤 해당 부분을 다시 인식하고, 이름이 틀리면 목록에서 직접 고르는 방식을 검토하고 있습니다.

사진 출처는 rizzlabzz의 [GymBro v2](https://universe.roboflow.com/rizzlabzz/gymbro/dataset/2)입니다. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)에 따라 원본을 축소하고 정답과 예측을 겹쳐 표시했습니다. [11월 1일 TFLite 검증 예제](../SKKU_1398_Fitness_ML/04_exports_and_reports/equipment26_tflite_20261101T034127Z/validate_tflite.py)에서 얻은 결과입니다.

### 실제 센터 사진으로 학습하면 새 구도에서도 잘 맞을까?

12월 4일 실험에서는 센터의 대표 사진 24장과 그 변형을 사용했습니다. 기존 기구를 구별하는 능력을 유지하려고 기존 학습 사진에서 얻은 원래 모델의 예측 점수도 함께 사용했습니다. 상자 좌표를 계산하는 층은 고정했지만, 종류별 순위가 바뀌면 화면에 표시할 상자도 달라집니다.

같은 사진을 가리거나 밝게 만든 변형에는 원본의 배경과 구도가 남습니다. 따라서 이 사진에서 이름을 잘 맞혀도 다른 날 찍은 사진에서 잘 구분한다고 판단할 수 없습니다. **새 구도에서의 평가를 남겨 두고 앱 모델 교체를 보류했습니다.**

### 같은 실물의 다른 구도와 학습하지 않은 실물에서 결과가 같을까?

12월 5일에는 기존 사진과 새로 확보한 사진을 기구와 구도별로 묶어 다시 학습했습니다. 이름이 불분명한 기구는 넣고 빼는 실험을 먼저 했고, 혼동이 줄어들지 않아 최종 후보에서는 제외했습니다. 기존 분류층을 직접 조정하면 다른 기구를 놓치는 문제가 생겨, 원래 가중치를 유지한 채 이름별 점수에 보정값을 더하도록 학습했습니다.

**같은 기구의 다른 구도에서는 레그 컬과 파워랙을 더 자주 맞혔습니다.** 반면 해당 실물의 사진을 통째로 빼고 학습했을 때는 적중이 늘지 않았고 오답 표시가 더 잦았습니다. 이 차이 때문에 보정 모델은 현장 테스트용으로 남겼습니다. [실험과 판단 근거](../SKKU_1398_Fitness_ML/04_exports_and_reports/equipment26_field_448_20261205/README.md)

## 성능 평가와 모델 선택

**사진 한 장에서 이름 하나를 먼저 보여주는 앱에는 [11월 29일 재제작본](../SKKU_1398_Fitness_ML/04_exports_and_reports/equipment26_min200_rebuild_20261129/README.md)을 권장합니다.** 회전 증강 후보는 기구별 탐지 평가에서 앞섰지만, 재제작본이 사진별 첫 후보와 상위 세 후보에 정답을 더 자주 올렸습니다.

- **후보 순위**는 한 사진에서 26종을 서로 비교합니다. 첫 번째 이름이 정답이면 Top-1 적중, 앞의 세 이름 중 정답이 있으면 Top-3 적중입니다. 정답 기구가 여럿인 사진은 그중 하나만 포함돼도 적중으로 셉니다.
- **탐지 점수**는 같은 종류의 예측을 여러 사진에 걸쳐 모으고, 정답 상자와 겹치는 정도를 고려해 평가합니다. 기구별 점수를 평균한 값이 mAP입니다. 한 종류의 탐지 점수가 높아져도 한 사진에서 다른 종류가 더 높은 점수를 받을 수 있습니다.

두 모델이 사진을 처리하는 내부 해상도도 달랐습니다. 같은 가중치에서 해상도를 바꿔도 탐지 점수가 달라졌습니다. 같은 해상도에서도 회전 증강 후보가 앞섰지만, 두 후보는 학습 사진 구성과 설정도 달라 차이 전체를 회전 증강의 효과로 볼 수 없습니다.

<details>
<summary>모델 선택에 사용한 내부 테스트와 검증 결과 보기</summary>

**11월 후보 비교**는 같은 내부 테스트 205장에 대한 결과입니다. 순위는 앱용 TFLite 출력, 탐지 점수는 정답 상자 207개를 사용한 별도 평가입니다.

| 모델 · 탐지 평가 크기 | 첫 후보 적중 | 상위 3개에 정답 포함 | mAP50 | mAP50–95 |
|---|---:|---:|---:|---:|
| 11월 29일 재제작본 · 640 | 184/205 | 198/205 | 91.95% | 77.18% |
| 회전 증강 후보 · 448 | 176/205 | 190/205 | 97.63% | 87.32% |

같은 448픽셀에서 재제작본의 mAP50은 94.42%, 회전 증강 후보는 97.63%였습니다. mAP50은 상자 겹침 비율(IoU) 0.50을 기준으로 삼습니다. mAP50–95는 이 기준을 0.50부터 0.95까지 높여 가며 평균한 값입니다.

[사진별 순위 평가 코드](../SKKU_1398_Fitness_ML/04_exports_and_reports/equipment26_v2_recovery/code/evaluate_app.py) · [기구별 후보 적중](../SKKU_1398_Fitness_ML/04_exports_and_reports/equipment26_v2_recovery/metrics/app_topk.json) · [해상도별 비교](../SKKU_1398_Fitness_ML/04_exports_and_reports/equipment26_v2_recovery/metrics/resolution_test_controls.csv) · [26종별 탐지 결과](../SKKU_1398_Fitness_ML/04_exports_and_reports/equipment26_v2_recovery/metrics/per_class_26.csv)

**12월 4일 센터 학습 전후**는 내부 검증 204장에서 두 모델 모두 448픽셀로 평가했습니다. 아래의 ‘이름과 위치’는 첫 이름이 맞고 같은 기구의 정답 상자와 IoU가 0.50 이상인 경우입니다.

| 항목 | 추가 학습 전 | 추가 학습 후 |
|---|---:|---:|
| 첫 후보 적중 | 189장 | 186장 |
| 상위 3개에 정답 포함 | 202장 | 196장 |
| 이름과 위치 동시 적중 | 186장 | 183장 |

[센터 학습 전후 검증 집계](../SKKU_1398_Fitness_ML/04_exports_and_reports/equipment26_center_448_20261204/metrics/internal_validation.json)

</details>

12월 5일의 첫 v4 보정 모델은 내부 테스트 205장 중 190장에서 이름과 위치를 함께 맞혔습니다. 같은 448픽셀 기본 모델은 189장, 640픽셀 v3 권장본은 184장이었습니다. 해상도를 고정하면 보정 학습으로 늘어난 적중은 한 장입니다. 다시 학습한 배포 파일의 독립적인 현장 검증은 남아 있습니다. [현장 분리 평가와 내부 테스트](../SKKU_1398_Fitness_ML/04_exports_and_reports/equipment26_field_448_20261205/README.md#두-종류의-현장-평가)

[새 v4 실험](../SKKU_1398_Fitness_ML/04_exports_and_reports/equipment26_field_448_20261205/SELECTIVE.md)은 이미 맞힌 사진의 점수를 유지하도록 학습했습니다. 같은 실물의 다른 구도 20장에서 기존 v4보다 2장 더 맞혔고, 실물을 통째로 뺀 조건에서는 9장으로 같았습니다. 내부 테스트는 189/205장, 인위적으로 가린 테스트는 176/205장입니다.

## 한계와 다음 검증

- **현장 성능**은 새로 촬영한 사진으로 확인해야 합니다. 기존 내부 테스트의 실패 사례를 다음 실험 설계에 활용했으므로 그 테스트만으로 현장 성능을 판단하기 어렵습니다.
- **여러 기구와 부분 가림**을 평가할 때는 사진 속 기구마다 상자를 붙이고, 사용자가 선택한 대상을 따로 기록할 계획입니다. 같은 기구의 연속 사진과 잘라낸 부분은 같은 묶음에 두어 학습과 평가에 걸치지 않게 합니다.
- **앱 사용성**은 원하는 기구가 후보에 있었는지, 처음 표시한 이름이 맞았는지, 다시 선택하면 찾았는지로 나눠 확인합니다. 실기기에서는 사진을 넣고 결과를 보기까지 걸리는 시간도 측정해야 합니다.

새 현장 사진을 반영한 비교 학습과 [영역 재선택 참고 코드](../SKKU_1398_Fitness_ML/04_exports_and_reports/equipment26_field_448_20261205/code/selection.py)의 기능 점검은 완료했습니다. 앱 화면 연결과 독립적인 현장 검증은 남아 있습니다. 센터 원본, 사진별 라벨·좌표와 예측 기록은 공개하지 않습니다.

## 저장소 구조와 재현 방법

| 확인하려는 내용 | 위치 |
|---|---|
| 기구별 출처·수집량·학습량 | [TRAINING_DATA.md](../TRAINING_DATA.md) · [02_dataset](../SKKU_1398_Fitness_ML/02_dataset) |
| 라벨 생성과 데이터 검사 | [docs](LABELING_AND_TRAINING.md) · [데이터 준비 코드](../SKKU_1398_Fitness_ML/02_dataset/SKKU1398_equipment_v1/yolo/prepare_equipment26_min100_v2.py) |
| Colab 학습과 실행 기록 | [01_notebooks](../SKKU_1398_Fitness_ML/01_notebooks) · [03_training_runs](../SKKU_1398_Fitness_ML/03_training_runs) |
| 모델·코드·평가 결과 | [04_exports_and_reports](../SKKU_1398_Fitness_ML/04_exports_and_reports) · [재제작본 가중치](../SKKU_1398_Fitness_ML/04_exports_and_reports/equipment26_min200_rebuild_20261129/model/equipment26_min200.pt) |
| 12월 5일 현장 테스트 후보 | [TFLite](../SKKU_1398_Fitness_ML/04_exports_and_reports/equipment26_field_448_20261205/model/equipment26_field_448.tflite) · [실행과 재현](../SKKU_1398_Fitness_ML/04_exports_and_reports/equipment26_field_448_20261205/README.md) |
| 이전 실험용 TFLite | [회전 증강 후보](../SKKU_1398_Fitness_ML/04_exports_and_reports/equipment26_v2_recovery/model/equipment26_anysize.tflite) · [센터 추가 학습 후보](../SKKU_1398_Fitness_ML/04_exports_and_reports/equipment26_center_448_20261204/model/equipment26_center_448.tflite) |

학습을 재현하려면 [v2 노트북](../SKKU_1398_Fitness_ML/01_notebooks/equipment26_min100_round1_20261101.ipynb)에 기록된 원본 사진과 라벨을 준비하고, [11월 보강 자료](../SKKU_1398_Fitness_ML/04_exports_and_reports/equipment26_min200_20261124/README.md)와 [재제작 순서](../SKKU_1398_Fitness_ML/04_exports_and_reports/equipment26_min200_rebuild_20261129/README.md#재현)를 따릅니다. [회전 증강 실험](../SKKU_1398_Fitness_ML/04_exports_and_reports/equipment26_v2_recovery/README.md)과 [센터 추가 학습](../SKKU_1398_Fitness_ML/04_exports_and_reports/equipment26_center_448_20261204/README.md)은 시작 가중치와 필요한 데이터가 다릅니다. 센터 실험의 완전한 재현에는 비공개 자료가 필요합니다.
