from pathlib import Path
import json
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = ROOT / "data" / "raw_keypoints"
CLIPS_CSV = ROOT / "data" / "clips.csv"
TEST_DIR = ROOT / "data" / "test_keypoints"
TEST_CSV = ROOT / "data" / "test_clips.csv"
OUTPUT_DIR = ROOT / "data" / "dataset"
TEST_OUTPUT_DIR = ROOT / "data" / "test_dataset"   # 테스트 데이터 (p4 입력)

SEQ_LENGTH = 30
STRIDE = 5          # 스윙 시퀀스 시작점 간격 (프레임)
FPS = 30            # 키포인트 프레임 속도

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def load_raw_keypoints(path):
    if path.suffix == ".npy":
        # Processed keypoints: (T, 33, 3)
        motion = np.load(path)

        if motion.ndim == 3 and motion.shape[1:] == (33, 3):
            return motion

        raise ValueError(f"Invalid processed data shape: {motion.shape}")

    elif path.suffix == ".npz":
        # Raw keypoints: (T * 33, 6)
        data = np.load(path, allow_pickle=True)["data"]

        df = pd.DataFrame(
            data,
            columns=["frame", "landmark", "x", "y", "z", "visibility"]
        )

        pts_seq = []

        for _, group in df.groupby("frame"):
            group = group.sort_values("landmark")
            pts = group[["x", "y", "z"]].values
            pts_seq.append(pts)

        return np.array(pts_seq)

def create_sequences(motion, swing_frame):
    """
    motion: (T, 33, 3)
    swing_frame: 스윙 시작 프레임 s
    return: (N, SEQ_LENGTH, 99)

    스윙 프레임 s를 포함하는 30프레임 시퀀스만 만든다.
    시작점: max(0, s-29) ~ min(s, T-30), STRIDE 간격
    (마지막 시작점이 간격에 걸리지 않으면 마지막 시작점을 추가)
    """
    if motion.ndim != 3 or motion.shape[1:] != (33, 3):
        raise ValueError(f"Invalid motion shape: {motion.shape}")

    if not np.isfinite(motion).all():
        raise ValueError("Motion contains NaN or Inf")

    lo = max(0, swing_frame - SEQ_LENGTH + 1)
    hi = min(swing_frame, len(motion) - SEQ_LENGTH)
    if hi < lo:
        return []

    starts = list(range(lo, hi + 1, STRIDE))
    if starts[-1] != hi:
        starts.append(hi)

    sequences = []

    for start in starts:
        clip = motion[start:start + SEQ_LENGTH]
        sequences.append(clip.reshape(SEQ_LENGTH, 99))

    return sequences


def swing_frame_of(start_sec, swing_start_sec):
    """스윙 프레임 s = round((swing_start_sec - start_sec) × 30). npz의 0번 프레임 = start_sec"""
    return int(round((swing_start_sec - start_sec) * FPS))


def build_dataset():
    # 클래스 = 파일 이름의 "_v" 앞부분 (예: NohSihwan_v04 → NohSihwan)
    class_paths = {}
    for p in sorted(INPUT_DIR.glob("*.npz")):
        class_paths.setdefault(p.stem.split("_v")[0], []).append(p)
    class_names = sorted(class_paths)

    if not class_names:
        raise RuntimeError(f"No keypoint files found: {INPUT_DIR}")

    labels = {
        name: i
        for i, name in enumerate(class_names)
    }

    # 클립별 시작 시각·스윙 시각 (video_id = npz 파일 이름)
    info = pd.read_csv(CLIPS_CSV, encoding="utf-8-sig").set_index("video_id")

    # train/validation 분할은 여기서 하지 않음 → p3_train.py --cv 에서 클립 단위 5-fold
    X, y, clips = [], [], []

    for name in class_names:
        label = labels[name]
        paths = class_paths[name]

        print(f"\nClass: {name}")
        print(f"  Videos: {len(paths)}")

        for path in paths:
            motion = load_raw_keypoints(path)
            s = swing_frame_of(info.loc[path.stem, "start_sec"], info.loc[path.stem, "swing_start_sec"])

            # 라벨 기준(clips.csv)의 스윙 시작 시각으로 스윙 구간만 사용
            sequences = create_sequences(motion, s)

            if not sequences:
                print(f"  Skipped (too short): {path.name}")
                continue
            print(f"  {path.stem}: T={len(motion)}, swing frame {s}, {len(sequences)} sequences")

            X.extend(sequences)
            y.extend([label] * len(sequences))
            clips.extend([path.stem] * len(sequences))

    if not X:
        raise RuntimeError("No valid sequences were created.")

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.int64)
    clips = np.asarray(clips)

    np.save(OUTPUT_DIR / "X.npy", X)
    np.save(OUTPUT_DIR / "y.npy", y)
    np.save(OUTPUT_DIR / "clip.npy", clips)

    with open(OUTPUT_DIR / "labels.json", "w", encoding="utf-8") as f:
        json.dump(labels, f, indent=2, ensure_ascii=False)

    print("\nDataset created successfully!")
    print("X:   ", X.shape)
    print("y:   ", y.shape)
    print("clip:", clips.shape)
    print("Labels:", labels)
    print("Sequences per class:",
          {name: int((y == i).sum()) for name, i in labels.items()})

    build_test_dataset(labels)


def swing_starts(T, s):
    """create_sequences가 쓰는 시퀀스 시작 프레임 (p4의 CSV·데모 화면용)"""
    lo, hi = max(0, s - SEQ_LENGTH + 1), min(s, T - SEQ_LENGTH)
    if hi < lo:
        return []
    starts = list(range(lo, hi + 1, STRIDE))
    if starts[-1] != hi:
        starts.append(hi)
    return starts


def load_test_swing_seqs(csv_path, kp_dir, clips_by_label):
    """테스트 클립별 스윙 시퀀스 (학습 데이터와 같은 create_sequences 사용)
    반환: seqs {video_id: (N,30,99) float32}, meta {video_id: {"T", "swing_frame", "starts"}}"""
    info = pd.read_csv(csv_path, encoding="utf-8-sig").set_index("video_id")
    seqs, meta = {}, {}
    for names in clips_by_label.values():
        for n in names:
            motion = load_raw_keypoints(Path(kp_dir) / f"{n}.npz")     # (T,33,3), 프레임 빠짐 없음 → index = frame
            s = swing_frame_of(info.loc[n, "start_sec"], info.loc[n, "swing_start_sec"])
            x = np.asarray(create_sequences(motion, s), dtype=np.float32)
            starts = swing_starts(len(motion), s)
            # 시작 프레임 목록이 create_sequences가 실제로 자른 구간과 같은지 확인
            expect = np.asarray([motion[st:st + SEQ_LENGTH].reshape(SEQ_LENGTH, 99) for st in starts],
                                dtype=np.float32)
            if x.shape != expect.shape or x.tobytes() != expect.tobytes():
                raise RuntimeError(f"{n}: 시작 프레임 {starts}가 create_sequences 결과와 다름")
            seqs[n] = x
            meta[n] = {"T": len(motion), "swing_frame": s, "starts": starts}
    return seqs, meta


def build_test_dataset(labels):
    """
    테스트 데이터 (학습·검증에 쓰지 않음). 키포인트는 p1_create_test_keypoints.py로 만든다.
    입력: data/test_clips.csv (clips.csv와 같은 열: label, video_id, start_sec, swing_start_sec ...)
          data/test_keypoints/<video_id>.npz
    라벨: 학습 데이터와 같은 번호 (labels = 클래스 이름순 = p3가 체크포인트에 저장하는 클래스 순서)
    출력: data/test_dataset/X_test.npy (N,30,99) float32, y_test.npy (N,) int64, clip_test.npy (N,)
    """
    if not TEST_CSV.exists() or not TEST_DIR.exists():
        print("\n테스트 데이터 없음, 건너뜀")
        return

    tc = pd.read_csv(TEST_CSV, encoding="utf-8-sig")
    unknown = set(tc["label"]) - set(labels)
    if unknown:
        raise ValueError(f"Unknown label in test_clips.csv: {unknown}")

    # 프레임이 빠지면 load_raw_keypoints 결과의 index ≠ 프레임 번호가 되므로 먼저 확인
    for v in tc["video_id"]:
        frames = np.unique(np.load(TEST_DIR / f"{v}.npz", allow_pickle=True)["data"][:, 0]).astype(int)
        if not np.array_equal(frames, np.arange(frames.max() + 1)):
            raise ValueError(f"{v}: 빠진 프레임 {sorted(set(range(frames.max() + 1)) - set(frames))}")

    clips_by_label = {}
    for r in tc.itertuples():
        clips_by_label.setdefault(r.label, []).append(r.video_id)
    seqs, meta = load_test_swing_seqs(TEST_CSV, TEST_DIR, clips_by_label)

    names = list(tc["video_id"])                                        # test_clips.csv 순서
    X = np.concatenate([seqs[n] for n in names]).astype(np.float32)
    y = np.concatenate([[labels[l]] * len(seqs[n]) for n, l in zip(names, tc["label"])]).astype(np.int64)
    clips = np.concatenate([[n] * len(seqs[n]) for n in names])

    print("\nTest clips:")
    for n, l in zip(names, tc["label"]):
        m = meta[n]
        print(f"  {n} ({l}): T={m['T']}, swing frame {m['swing_frame']}, {len(seqs[n])} sequences, starts {m['starts']}")

    TEST_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    np.save(TEST_OUTPUT_DIR / "X_test.npy", X)
    np.save(TEST_OUTPUT_DIR / "y_test.npy", y)
    np.save(TEST_OUTPUT_DIR / "clip_test.npy", clips)
    print("X_test:", X.shape, "→ data/test_dataset/")


if __name__ == "__main__":
    build_dataset()
