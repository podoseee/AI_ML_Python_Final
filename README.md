# 3D 관절 좌표로 댄스 기본 동작 분류

스마트폰 영상에서 추출한 MediaPipe 3D 관절 좌표로 양팔 들기, 사이드 스텝, 니 리프트를 분류합니다. 직접 촬영한 18개 영상 중 12개는 학습, 3개는 검증, 3개는 별도 테스트에 사용했습니다.

## 설치

Python 3.10 환경에서 저장소 루트로 이동한 뒤 실행합니다. Windows CPU 환경에서 PyTorch 2.8.0으로 실험했습니다. [PyTorch 버전별 설치 안내](https://pytorch.org/get-started/previous-versions/#v280)

```sh
python -m pip install -r requirements.txt
```

## 학습과 평가 재현

`data/raw_keypoints/<동작>/`의 학습·검증용 NPZ와 `data/test_keypoints/<동작>/`의 별도 테스트 NPZ에서 시작합니다.

```sh
python scripts/run_action_experiments.py
```

스크립트는 원본 영상 단위로 학습·검증을 고정하고, 30프레임 구간을 15프레임 간격으로 만듭니다. 원본 좌표 기준선, 바닥 높이 보정, 클래스 손실 가중치를 비교합니다. 바닥 보정은 실험 중에 기존 `p1_2_post_processing.py`의 함수를 적용합니다. 검증 결과로 최종 모델을 고른 후에 테스트를 실행합니다.

최종 가중치와 전처리 설정은 `checkpoints/final_mlp.pth`와 `checkpoints/final_mlp.json`에 저장합니다. 영상별 예측과 분할 목록은 `results/experiment_results.json`, 비교표는 `results/validation_summary.csv`, 혼동 행렬은 `results/confusion_matrix.png`에서 확인할 수 있습니다.

## 데모 실행

```sh
python scripts/p4_predict.py data/test_keypoints/side_step/17.npz --model checkpoints/final_mlp.pth --no-view
```

이 명령은 영상 전체의 예측과 클래스별 평균 확률을 표시합니다. `--no-view`를 빼면 Viser에서 스켈레톤과 예측 라벨을 확인할 수 있습니다. 제출용 데모 MP4는 테스트 영상 16~18번 위에 실제 동작과 영상별 예측을 표시해 만들었습니다. 원본 영상과 데모 영상은 별도로 관리합니다.

## 결과

세 실험 모두 검증 영상 3/3개와 검증 구간 12/13개를 맞혔습니다. 동점에서 추가 보정과 손실 가중치가 없는 원본 좌표 MLP를 선택했습니다. 별도 테스트는 영상 2/3개(66.7%), 구간 13/18개(72.2%)를 맞혔습니다. 17번 사이드 스텝은 니 리프트로 분류됐으며, 해당 영상의 다섯 구간 중 한 구간에서 사이드 스텝을 맞혔습니다.
