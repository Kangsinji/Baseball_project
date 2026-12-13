# scripts/download_and_extract.py

import os
import sys
import cv2
import numpy as np
import pandas as pd
from pytubefix import YouTube
import mediapipe as mp
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos")
RAW_KEYPOINT_DIR = os.path.join(ROOT, "data", "raw_keypoints")
RAW_TEST_DIR = os.path.join(ROOT, "data", "test_keypoints")
CLIP_VIDEO_DIR = os.path.join(ROOT, "data", "clip_videos")   # 잘라낸 구간 영상 저장 위치
TARGET_FPS = 30   # 데이터셋 기준 fps

os.makedirs(RAW_VIDEO_DIR, exist_ok=True)
os.makedirs(RAW_KEYPOINT_DIR, exist_ok=True)

mp_pose = mp.solutions.pose

def download_youtube(url, label, video_id):
    # 제목 대신 video_id로 저장 → 제목의 특수문자('|' 등) 때문에 경로가 어긋나는 문제 방지
    out_dir = os.path.join(RAW_VIDEO_DIR, label)
    filepath = os.path.join(out_dir, f"{video_id}.mp4")
    if os.path.exists(filepath) and os.path.getsize(filepath) > 0:
        print(f"🎬 Already exists → {filepath}")
        return filepath, video_id
    yt = YouTube(url)
    yt.streams.filter(file_extension='mp4').first().download(
        output_path=out_dir,
        filename=f"{video_id}.mp4"
    )
    print(f"🎬 Downloaded → {filepath}")
    return filepath, video_id

def cut_clip(video_path, start_sec, end_sec, out_path, target_fps=TARGET_FPS):
    cap = cv2.VideoCapture(video_path)
    src_fps = cap.get(cv2.CAP_PROP_FPS)                  # 원본 fps (60)
    step = max(1, round(src_fps / target_fps))           # 60 → 30이면 2프레임마다 1장
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    start_f = int(round(start_sec * src_fps))
    end_f = int(round(end_sec * src_fps))

    for _ in range(start_f):                             # 시작 프레임까지 건너뛰기
        cap.grab()                                       # (set()으로 점프하면 위치가 어긋날 수 있음)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"),
                             src_fps / step, (w, h))
    n = 0
    for f in range(start_f, end_f):
        ret, frame = cap.read()
        if not ret:
            break
        if (f - start_f) % step == 0:
            writer.write(frame)
            n += 1
    cap.release()
    writer.release()
    return n  # 저장한 프레임 수

def extract_3d_keypoints(video_path, dir_path =RAW_KEYPOINT_DIR, name ="Data", crop=None):
    # crop: (x1, y1, x2, y2) 0~1 비율. 타자 영역만 잘라 넣어서 투수가 대신 잡히지 않게 함
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    pose_rows = []

    pbar = tqdm(total=total_frames, desc="Extracting BlazePose 3D",
                ascii=True,          # unicode 막대 → ASCII 막대로 변경
                dynamic_ncols=False,  # 윈도우 콘솔 버그 방지,
                disable=True
                )
    frame_idx = 0

    # 클립마다 포즈 모델을 새로 만들고 클립이 끝나면 닫음
    # (모델을 공유하면 앞 클립의 추적·스무딩 상태가 다음 클립으로 이어져 잘못된 자세를 계속 추적함)
    with mp_pose.Pose(
        static_image_mode=False,
        model_complexity=2,
        smooth_landmarks=True,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as pose:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if crop is not None:
                h, w = frame.shape[:2]
                x1, y1, x2, y2 = crop
                frame = frame[int(y1 * h):int(y2 * h), int(x1 * w):int(x2 * w)]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = pose.process(rgb)

            if res.pose_world_landmarks:
                for i, lm in enumerate(res.pose_world_landmarks.landmark):
                    pose_rows.append({
                        "frame": frame_idx,
                        "landmark": i,
                        "x": lm.x,
                        "y": -lm.y,      # flip for unity-like coords
                        "z": lm.z,
                        "visibility": lm.visibility,
                    })

            frame_idx += 1
            pbar.update(1)
    cap.release()
    pbar.close()

    df = pd.DataFrame(pose_rows)

    # extract local positions from pelvis


    out_path = f"{dir_path}/{name}.npz"
    np.savez(out_path, data=df.to_numpy())
    print(f"📌 Saved 3D keypoints → {out_path}")

def main():
    # clips.csv에서 원본 영상(video_id)의 원하는 구간 단위로 처리
    clips = pd.read_csv(os.path.join(ROOT, "data", "clips.csv"), encoding="utf-8-sig")
    for _, row in clips.iterrows():
        # 원본은 raw_videos에 이미 있으므로 다운로드는 건너뛰고 경로만 받음
        video_path, name = download_youtube(row["source_url"], row["label"], row["video_id"])

        # 1) 원하는 구간만 30fps로 잘라 clip_videos에 저장
        clip_path = os.path.join(CLIP_VIDEO_DIR, row["label"], f"{name}.mp4")
        n = cut_clip(video_path, row["start_sec"], row["end_sec"], clip_path)

        # 2) 잘라낸 클립의 타자 영역(crop_*)에서만 키포인트 추출
        crop = (row["crop_x1"], row["crop_y1"], row["crop_x2"], row["crop_y2"])
        print(f"{name}: crop x1={crop[0]}, y1={crop[1]}, x2={crop[2]}, y2={crop[3]}")
        extract_3d_keypoints(clip_path, RAW_KEYPOINT_DIR, name, crop=crop)

        # 3) 사람이 검출된 프레임 수 확인
        data = np.load(os.path.join(RAW_KEYPOINT_DIR, f"{name}.npz"), allow_pickle=True)["data"]
        detected = len(np.unique(data[:, 0])) if len(data) else 0
        print(f"{name}: {row['start_sec']}~{row['end_sec']}s → 클립 {n}프레임, 검출 {detected}프레임")

if __name__ == "__main__":
    main()
