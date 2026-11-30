# 인공지능과 머신러닝 기말 프로젝트

댄스 영상에서 관절의 3D 좌표를 추출하고, 바닥 높이를 보정하기 전과 후의 움직임을 비교하는 프로젝트입니다.

## 환경 설정과 실행

터미널에서 이 저장소의 최상위 폴더로 이동한 뒤, 아래 명령을 순서대로 실행하세요. 첫 번째 명령은 `environment.yml`에 따라 Python 3.10과 필요한 패키지를 설치합니다. 두 번째 명령은 설치한 환경을 활성화합니다.

```sh
conda env create -f environment.yml
conda activate ai_ml_final
python scripts/p1_create_raw_keypoints.py
python scripts/p1_2_post_processing.py
```

1. **3D 관절 좌표 추출.** `p1_create_raw_keypoints.py`는 선정한 영상 5개를 내려받습니다. MediaPipe BlazePose로 포즈를 감지한 프레임마다 관절 33개의 좌표를 추출해 `data/raw_keypoints/`에 `.npz` 파일로 저장합니다.
2. **바닥 높이 보정.** `p1_2_post_processing.py`는 프레임마다 두 발끝 중 더 낮은 쪽을 기준으로 관절의 높이를 보정합니다. 영상별로 원본 NumPy 배열(`_raw.npy`), 보정된 배열(`_target.npy`), Unity에서 사용할 CSV(`_target.csv`)를 `data/processed/`에 저장합니다. 저장이 끝나면 브라우저에서 `http://localhost:4242`를 열어 Viser 미리보기를 볼 수 있습니다. 재생을 끝내려면 터미널에서 `Ctrl+C`를 누르세요.

## 선택 사항 · 스무딩과 전후 비교

30 FPS로 추출한 영상에 추가 스무딩을 적용하고, 보정 전후 비교 그래프와 지표를 만들려면 아래 명령을 실행하세요.

```sh
python scripts/p1_3_analyze_and_smooth.py --fps 30
```

비교 그래프와 지표는 `results/`에, 스무딩한 움직임 데이터는 `data/processed/`에 저장됩니다.

이 저장소에는 소스 코드와 실행 환경 설정이 들어 있습니다. 원본 영상과 추출·처리 결과는 스크립트를 실행하면 내 컴퓨터에 생성됩니다.
