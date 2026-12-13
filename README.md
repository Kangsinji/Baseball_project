# 타격폼만 보고 KBO 타자 맞히기

야구 팬은 얼굴이나 등번호가 보이지 않아도 타격폼만 보고 어떤 타자인지 알아본다.
이 프로젝트는 모델도 그렇게 할 수 있는지 확인한다.
중계 화면에서 KBO 우타자 3명(양의지, 노시환, 김도영)의 스윙 동작을 MediaPipe BlazePose 3D 키포인트로 뽑는다.
그 키포인트만 입력으로 1D-CNN이 어느 타자인지 분류한다.
얼굴, 유니폼, 등번호 같은 겉모습 정보는 쓰지 않고 관절 33개의 움직임만 쓴다.

- 클래스 (3개): `KimDoyoung`(김도영), `NohSihwan`(노시환), `YangEuiji`(양의지). 모두 우타자다.
- 학습 데이터: 클래스마다 서로 다른 중계 영상 5개에서 정면(투수 뒤) 와이드 화면 클립을 1개씩 잘랐다. 총 15클립이다.
- 테스트 데이터: 학습에 쓰지 않은 경기의 중계 영상에서 선수마다 1클립씩, 총 3클립을 잘랐다. 학습·검증·모델 선택에 쓰지 않았고, 최종 모델을 정한 뒤 한 번만 평가했다.
- 입력: 스윙 시작 프레임을 포함하는 30프레임 시퀀스 (30 × 33관절 × xyz = 30 × 99). 학습 15클립에서 시퀀스 93개, 테스트 3클립에서 18개가 나온다.
- 모델: 1D-CNN (Conv1d 2층 + 시간축 max pooling + Linear). 학습 파라미터는 52,483개다.

## 폴더 구조

```
Baseball_project/
├─ README.md
├─ environment.yml
├─ requirements.txt
├─ scripts/
│  ├─ p1_create_raw_keypoints.py   # 영상 → 키포인트 (.npz)  ※ 원본 영상 필요
│  ├─ p2_create_dataset.py         # 키포인트 → 스윙 구간 30프레임 시퀀스 (학습 data/dataset/, 테스트 data/test_dataset/)
│  ├─ p3_train.py                  # 1D-CNN 학습: --cv (클립 단위 5-fold 평가) / 옵션 없음 (최종 모델 학습·저장)
│  ├─ p1_create_test_keypoints.py  # 테스트 영상 → 키포인트 (data/test_keypoints/)  ※ 원본 영상 필요
│  └─ p4_predict.py                # 최종 모델로 테스트 예측 (+ --show / --unity / --video)
├─ utils/
│  └─ viser_test.py                # 3D 키포인트 뷰어 (p4 --show)
├─ data/
│  ├─ clips.csv                    # 학습 클립 정보 (라벨, 출처 URL, 구간, 스윙 시작 시각)
│  ├─ raw_keypoints/*.npz          # 학습 클립 15개의 3D 키포인트
│  ├─ test_clips.csv               # 테스트 클립 정보 (clips.csv와 같은 열 + crop)
│  ├─ test_keypoints/*.npz         # 테스트 클립 3개의 3D 키포인트
│  ├─ dataset/                     # p2 출력 (실행하면 생성, 저장소에는 없음)
│  └─ test_dataset/                # p2 출력 (실행하면 생성, 저장소에는 없음)
├─ checkpoints/
│  └─ final_cnn1d.pth              # 최종 모델 (p3_train.py 출력)
└─ results/                        # 실행하면 생성 (저장소에는 없음)
   ├─ cv_results.csv, cv_confusion.png          # p3 --cv
   └─ test/                                      # p4
```

키포인트 형식: `.npz`의 `data` 배열 (T×33, 6) = frame, landmark, x, -y, z, visibility

## 환경 설치

Python 3.9.25, Windows 11, CPU에서 실행을 확인했다. `environment.yml`로 새로 만든 환경(Python 3.9.23)에서도 p2·p3 결과가 같았다.

```bash
# conda
conda env create -f environment.yml
conda activate ai_ml_final

# 또는 pip
pip install -r requirements.txt
```

| 용도 | 패키지 (environment.yml, requirements.txt와 같은 버전) |
|---|---|
| p2·p3·p4 | numpy 1.26.4, pandas 2.3.3, matplotlib 3.9.4, torch 2.8.0 |
| p1·p1_create_test_keypoints | mediapipe 0.10.21, opencv-contrib-python 4.11.0.86, protobuf 4.25.9, pytubefix 11.2.1, tqdm 4.70.1 |
| utils/viser_test.py, p4 `--show` | viser 1.1.1 |

`p4_predict.py --video`(데모 영상)는 위 패키지 외에 imageio-ffmpeg(H.264 저장)가 더 필요하다. Pillow는 matplotlib과 함께 설치된다.
한글 자막은 Windows 글꼴(`C:\Windows\Fonts\malgun.ttf`, `seguisym.ttf`)을 쓴다.

```bash
pip install imageio-ffmpeg==0.6.0
```

## 실행 순서

```bash
# 1) 영상 → 키포인트 (생략 가능: data/raw_keypoints/ 에 npz가 들어 있음)
python scripts/p1_create_raw_keypoints.py

# 2) 테스트 키포인트 (생략 가능: data/test_keypoints/ 에 npz가 들어 있음)
python scripts/p1_create_test_keypoints.py

# 3) 데이터셋 만들기 → 학습 data/dataset/X.npy, y.npy, clip.npy, labels.json
#                      테스트 data/test_dataset/X_test.npy, y_test.npy, clip_test.npy
python scripts/p2_create_dataset.py

# 4) 학습
python scripts/p3_train.py --cv    # 클립 단위 5-fold × 시드 42·43·44 평가 → results/cv_results.csv, cv_confusion.png
python scripts/p3_train.py         # 데이터 전체(93개)로 최종 모델 학습 → checkpoints/final_cnn1d.pth

# 5) 테스트 예측 → results/test/test_seq_preds.csv, test_clip_preds.csv, test_confusion.png, test_log.txt
python scripts/p4_predict.py
```

- p2는 `data/clips.csv`의 `start_sec`, `swing_start_sec`로 스윙 프레임 s = round((swing_start_sec − start_sec) × 30)을 구한다. 그 프레임을 포함하는 30프레임 시퀀스를 시작점 5프레임 간격으로 자른다.
- 검증은 원본 영상(클립) 단위로 나눈다. fold k에서는 각 클래스의 k번째 클립(이름순)이 검증 데이터다. 같은 영상에서 나온 시퀀스가 학습과 검증에 함께 들어가지 않게 하기 위해서다.
- 테스트 시퀀스도 p2가 같은 함수(`create_sequences`)로 자른다. 테스트 클립 정보는 `data/test_clips.csv`(clips.csv와 같은 열)에서 읽고, 라벨 번호는 학습 데이터와 같다(클래스 이름순 = 체크포인트의 클래스 순서).
- p4는 모델 클래스를 `p3_train.py`의 `ActionCNN1D`에서 불러 쓴다.
- p4는 시퀀스마다 세 선수의 확률(softmax)을 내고, 클립 예측은 그 클립 시퀀스들의 확률 평균이 가장 큰 선수다.

### 데모와 시각화 (p4 옵션)

```bash
python scripts/p4_predict.py --video                    # 데모 영상 → results/test/demo.mp4 (1280×720, 30fps, H.264, 약 61초)
python scripts/p4_predict.py --show KimDoyoung_t01     # 3D 키포인트 재생 → 브라우저에서 http://localhost:8080 (Ctrl+C로 종료)
python scripts/p4_predict.py --unity                    # Unity용 CSV → data/output/<클립>_<예측>.csv
```

- `--video`는 원본 클립 영상(`data/clip_videos/`)이 필요하다. 영상은 저작권 때문에 저장소에 없으므로 `p1_create_test_keypoints.py`로 먼저 받아야 한다.
- `--video`는 다시 예측한 결과가 저장된 `results/test/test_seq_preds.csv`와 다르면 영상을 만들지 않고 멈춘다. 그래서 그 전에 `python scripts/p4_predict.py`를 한 번 실행해야 한다.
- 데모 영상 구성: 시작 자막 → 클립마다(양의지 → 노시환 → 김도영) 제목, 실제 속도 재생(2D 뼈대, 정답), 스윙 구간 시퀀스 6개를 0.5배속으로(세 선수 확률 막대, 예측과 맞음 ✓ / 틀림 ✗·빨간 테두리), 클립 결과 카드.

## 결과 (CPU 기준)

### 검증 (클립 단위 5-fold)

`python scripts/p3_train.py --cv` 결과. 5개 fold의 검증 예측을 모아 시드마다 정확도를 쟀고, 아래는 시드 3개의 평균 ± 표준편차다.

| 모델 | 검증 정확도 | 김도영 recall | 노시환 recall | 양의지 recall |
|---|---|---|---|---|
| 1D-CNN (최종) | **95.3 ± 3.3%** (시드 42/43/44: 98.9 / 92.5 / 94.6%) | 0.925 | 0.938 | 1.000 |

- GPU에서 실행하거나 라이브러리 버전이 다르면 숫자가 조금 달라질 수 있다.
- 검증 데이터는 클래스당 5클립, 총 15클립뿐이라 영상 하나에 따라 결과가 크게 흔들릴 수 있다.

### 테스트 (1회 평가)

`python scripts/p4_predict.py` 결과. 최종 모델(`checkpoints/final_cnn1d.pth`)로 한 번만 평가했다.

| 클립 | 정답 | 클립 예측 (시퀀스 확률 평균) | 맞힌 시퀀스 |
|---|---|---|---|
| YangEuiji_t01 | 양의지 | 양의지 (0.91) ✓ | 6/6 |
| NohSihwan_t01 | 노시환 | 노시환 (0.75) ✓ | 5/6 |
| KimDoyoung_t01 | 김도영 | 김도영 (0.65) ✓ | 4/6 |

- 시퀀스 단위 정확도 **83.3% (15/18)**, 클립 단위 정확도 **100% (3/3)**.
- 틀린 시퀀스 3개는 모두 김도영과 노시환 사이에서 나왔다. 검증에서 가장 많이 헷갈린 조합과 같다.
  - 김도영 구간 1·2 (스윙 앞쪽, 시작 프레임 61·66) → 노시환 (0.91, 0.62)
  - 노시환 구간 6 (스윙 뒤 프레임이 가장 많은 창, 시작 프레임 85) → 김도영 (0.58)
- 테스트는 클립 3개이고 시퀀스 18개가 서로 많이 겹친다. 표본이 작은 결과다.
- 테스트 영상은 학습 영상보다 타자가 작게 잡힌 화면이고, 김도영·양의지는 학습과 다른 시즌(2024) 경기다.

## 데이터 출처와 영상을 올리지 않은 이유

학습 데이터와 테스트 데이터는 유튜브 KBO 하이라이트와 타석 영상에서 잘랐다.
원본 영상과 잘라낸 클립은 저작권이 있어서 이 저장소에 올리지 않았다.
대신 영상에서 뽑은 3D 키포인트(`data/raw_keypoints/*.npz`, `data/test_keypoints/*.npz`)와 클립 정보만 올렸다.
각 클립의 출처 영상 주소는 `data/clips.csv`, `data/test_clips.csv`의 `source_url` 열에 있다.
