# v4 · 12월 4일 센터 사진과 부분 가림 학습

[AI Gym 운동기구 인식](../../../README.md) · [v1~v4 모델 파일과 학습 출발점](../../../docs/EXPERIMENTS.md#개발-단계와-모델-파일)

앱에는 [11월 29일 v3](../equipment26_min200_rebuild_20261129/README.md)를 권장합니다. 이 TFLite는 센터 사진으로 분류층을 추가 학습한 실험용 후보입니다. 학습 원본과 그 변형으로는 새 현장 사진의 정확도를 판단할 수 없습니다.

[모델 다운로드](model/equipment26_center_448.tflite) · [26종 번호표](model/classes.json) · [파일 크기와 SHA-256](model/checksums.json) · [학습 코드](code/train.py)

## 기존 내부 검증 204장

11월 29일 재제작본을 448픽셀로 바꾼 모델과 추가 학습 모델을 같은 204장에 실행했습니다. 자료는 이번 추가 학습에 사용하지 않았습니다. 별도의 테스트 205장 점수와 구분하세요.

| 사진 수 | 추가 학습 전 | 추가 학습 후 |
| --- | ---: | ---: |
| 1위 기구명 정답 | 189 | 186 |
| 상위 3개에 정답 포함 | 202 | 196 |
| 1위 기구명과 위치 정답 | 186 | 183 |
| 점수 0.25 이상으로 정답 이름 표시 | 188 | 184 |
| 점수 0.25 이상으로 정답 이름과 위치 표시 | 185 | 181 |

위치 적중은 1위 기구명이 맞고 해당 종류의 정답 상자 중 하나와 IoU가 0.50 이상인 경우입니다. 표는 사진별 적중 건수이고 mAP는 측정하지 않았습니다. [집계 JSON](metrics/internal_validation.json)

## 앱 연결과 파일 확인

[11월 29일 모델](../equipment26_min200_rebuild_20261129/README.md)과 같은 `rank` 서명을 사용합니다. 사진의 EXIF 방향을 보정한 다음 RGB `uint8 [1,H,W,3]`을 `image`로 전달하세요. 모델이 비율과 여백을 맞춥니다. `class_scores[26]`에서 가장 큰 값의 인덱스가 번호표의 `yolo_id`입니다. `best_boxes[26,4]`에서 같은 인덱스를 읽으면 원본 사진을 기준으로 0~1로 표시한 왼쪽·위·오른쪽·아래 좌표를 얻습니다.

이 폴더에서 아래 명령을 실행하면 Python 표준 라이브러리만으로 모델 해시와 출력 번호표를 확인할 수 있습니다.

    python code/verify.py

## 학습 방법과 재현 범위

좌우 반전, 크기·위치·밝기 변화, 부분 가림을 적용했습니다. 기존 학습 사진 520장에 대한 원래 모델의 예측을 함께 학습했습니다. stride 32 분류 경로의 1×1 합성곱 두 층을 Adam으로 50에포크 학습했고 가중치와 편향 총 8,586개가 바뀌었습니다. 특징 추출층과 상자 좌표를 계산하는 층은 고정했습니다. 기구 점수가 달라지면 1위로 선택되는 상자도 바뀝니다.

센터 사진, 사진별 라벨·좌표와 예측, 사진이 포함된 보고서는 공개하지 않습니다. 공개 코드에서는 별도 CSV에서 라벨을 읽습니다. 센터 사진과 임시 라벨을 가진 경우에만 같은 자료로 학습을 재현할 수 있습니다.

Linux x86-64에서 NumPy 2.3.5, SciPy 1.17.0, Pillow 13.0.0을 사용했습니다. 저장소 밖의 새 작업 폴더에 아래 파일을 준비하세요.

- code 폴더의 Python 파일과 model/classes.json을 작업 폴더 바로 아래에 복사합니다.
- [기준 모델](../equipment26_min200_rebuild_20261129/model/equipment26_anysize.tflite)을 base.tflite로, [TFLite C 2.21.0](https://github.com/google-ai-edge/flutter_litert/blob/daa3258ca23858bcde159d3371088d0e162a6fe1/linux/lib/libtensorflowlite_c-linux.so)을 lite.so로 저장합니다.
- 기존 프로젝트의 equipment26_min100_v2_update.zip, equipment26_additions_labeled_20261101.zip, equipment24_expanded_min100_20261031.zip을 각각 0.zip, 1.zip, 2.zip으로 저장합니다.
- 현장 사진을 photos 폴더에 숫자 두 자리 이상의 JPG로 저장합니다. 작업 폴더의 targets.csv에 `사진,용도,yolo_id,왼쪽,위,오른쪽,아래` 열을 둡니다. 사진 열은 파일명입니다. 용도는 종류별 한 장에 ‘대표’, 평가용 사진에 ‘추가 구도’, 식별할 수 없으면 ‘분류 보류’를 지정합니다. 좌표는 방향 보정 후 사진을 기준으로 0~1 범위입니다.

    mkdir work out
    export OPENBLAS_NUM_THREADS=1
    python make.py
    python tap.py
    python collect.py
    python train.py
    python evaluate.py field
    python evaluate.py val
    python summary.py

최종 모델과 평가 결과는 out에 저장됩니다. work와 out에는 현장 사진에서 파생된 자료가 있으므로 공개 저장소에 올리지 마세요.
