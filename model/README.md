# 앱 최종 파일 · 기본 v4

[프로젝트 소개](../README.md) · [앱 연동과 기구 번호표](../docs/APP.md) · [모델 선택 근거](../docs/EVALUATION.md)

- [equipment26_v4_selective_448.tflite](equipment26_v4_selective_448.tflite) · YOLO11n 기반, 내부 처리 크기 448 × 448, 10,673,216바이트
- [classes.json](classes.json) · 모델 번호, 센터 번호, 한글 이름, 영문 식별자

두 파일을 함께 사용하세요. 파일명의 `selective`는 위치가 맞은 오답을 골라 학습한 방식을 뜻합니다. 레그 컬·가슴 기구·랙의 추가 보정이나 네 방향 회전 판정은 포함하지 않습니다.

## 같은 파일인지 확인하기

[SHA256SUMS](SHA256SUMS)는 두 파일의 내용을 확인하는 값입니다. 저장소 루트에서 다음 명령을 실행하세요.

```bash
cd model
sha256sum -c SHA256SUMS
```

두 파일 모두 `OK`이면 됩니다. macOS에서는 `shasum -a 256 -c SHA256SUMS`, Windows PowerShell에서는 `Get-FileHash *.tflite, classes.json -Algorithm SHA256`으로 파일별 값을 대조할 수 있습니다.
