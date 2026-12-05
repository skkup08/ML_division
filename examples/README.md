# 사진 한 장으로 시험하기

[프로젝트 소개](../README.md) · [최종 파일](../model/) · [앱에서 결과 읽기](../docs/APP.md)

## 실행

터미널에서 `examples`와 `model`이 보이는 저장소 루트로 이동하세요.

```bash
python -m pip install ai-edge-litert numpy pillow
python examples/predict.py
```

다른 사진에서 점수가 0.25 이상인 후보를 최대 세 개 보려면 다음과 같이 실행합니다.

```bash
python examples/predict.py "photo.jpg" --top-k 3 --min-score 0.25
```

## 예제 결과

[photo.jpg](photo.jpg)에 최종 모델을 적용해 얻은 값입니다. 실행 환경에 따라 소수점 아래 값은 조금 달라질 수 있습니다. [predict.py](predict.py)가 모델 출력에 한글 이름과 센터 번호를 붙입니다.

```json
{
  "requires_confirmation": true,
  "candidates": [
    {
      "yolo_id": 13,
      "center_id": 14,
      "name_ko": "레그 익스텐션",
      "score": 0.8634,
      "box_xyxy": [0.1006, 0.0004, 0.968, 0.944]
    }
  ]
}
```

## 점검과 문제 해결

```bash
python -m unittest discover -s examples
```

[테스트](test_model.py)는 두 파일의 해시, 이름표, 후보가 없을 때의 처리, 예제 사진의 첫 후보, 가로·세로 입력의 출력 크기를 확인합니다.

| 증상 | 확인할 점 |
|---|---|
| 패키지를 찾을 수 없음 | 설치와 실행에 같은 Python 환경을 사용하세요. LiteRT를 설치할 수 없는 운영체제에서는 지원되는 Linux 환경에서 시험하세요. |
| 파일을 찾을 수 없음 | `model/`과 `examples/`가 같은 상위 폴더에 있는지 확인하세요. 사진 경로에 공백이 있으면 따옴표로 감싸세요. |
| 후보가 비어 있음 | 표시 기준을 넘긴 점수가 없습니다. 기구 전체가 보이게 다시 찍거나 목록에서 선택하세요. |
| 다른 기구가 첫 후보로 표시됨 | 위치 상자를 확인하세요. 원하는 기구의 영역을 골라 재시도하거나 이름을 직접 바꾸세요. |

## 사진 출처

rizzlabzz의 [GymBro v2](https://universe.roboflow.com/rizzlabzz/gymbro/dataset/2) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). 공개 데이터셋의 `IMG_0471-HEIC_jpg.rf.06a8d6c97b6ffeaf045082e75b6634ef.jpg`를 `photo.jpg`로 이름만 바꿨습니다. 내부 테스트에 포함된 실행 예제입니다. 이 사진의 이용 조건은 저장소 전체에 적용되지 않습니다.

## 확인한 범위

Linux CPU에서 TFLite C로 `rank`를 호출하고 예제의 이미지 읽기와 결과 처리 코드를 연결해 확인했습니다. 이 환경에서는 `ai-edge-litert`의 Python 인터페이스와 휴대폰 가속기에서 직접 실행하지 않았습니다.
