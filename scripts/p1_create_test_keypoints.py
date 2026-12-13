# scripts/p1_create_test_keypoints.py
# 테스트 클립(data/test_clips.csv)의 3D 키포인트 추출 — p1과 같은 방식 (p1 함수를 import해서 그대로 사용)
#   1) 원본 영상 data/raw_videos/<label>/<video_id>.mp4 (없으면 p1.download_youtube로 받음)
#   2) p1.cut_clip: start_sec~end_sec 구간을 30fps로 잘라 data/clip_videos/<label>/<video_id>.mp4
#   3) p1.extract_3d_keypoints: 같은 crop, 클립마다 새 Pose 모델 → data/test_keypoints/<video_id>.npz
#   4) 검출 프레임 수와 빠진 프레임 출력 (프레임이 빠지면 p2에서 배열 index ≠ 프레임 번호가 되므로 확인)
#   --overlay: 같은 Pose 설정으로 2D 뼈대를 그린 확인 영상 data/test_check/<video_id>_overlay.mp4
# 실행: C:\mp_ai_ml\python.exe scripts/p1_create_test_keypoints.py [--overlay]

import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p1_create_raw_keypoints as p1          # download_youtube, cut_clip, extract_3d_keypoints, mp_pose

ROOT = Path(__file__).resolve().parent.parent
TEST_CSV = ROOT / "data" / "test_clips.csv"
TEST_KP_DIR = ROOT / "data" / "test_keypoints"
CHECK_DIR = ROOT / "data" / "test_check"
FPS = 30
EDGES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24), (23, 25), (25, 27),
         (27, 29), (29, 31), (27, 31), (24, 26), (26, 28), (28, 30), (30, 32), (28, 32), (0, 11), (0, 12)]


def save_overlay(clip_path, crop, out_path, title, swing_frame):
    """p1과 같은 Pose 설정으로 다시 돌려 2D 뼈대를 그린 확인 영상 (crop 박스 주변만 확대)"""
    cap = cv2.VideoCapture(clip_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    x1, y1, x2, y2 = int(crop[0] * w), int(crop[1] * h), int(crop[2] * w), int(crop[3] * h)
    vx1, vy1 = max(0, x1 - int(0.06 * w)), max(0, y1 - int(0.04 * h))
    vx2, vy2 = min(w, x2 + int(0.06 * w)), min(h, y2 + int(0.04 * h))
    oh = 900
    ow = int((vx2 - vx1) * oh / (vy2 - vy1)) // 2 * 2
    out = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (ow, oh))
    f = 0
    with p1.mp_pose.Pose(static_image_mode=False, model_complexity=2, smooth_landmarks=True,
                         enable_segmentation=False, min_detection_confidence=0.5,
                         min_tracking_confidence=0.5) as pose:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            res = pose.process(cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2RGB))
            img = frame.copy()
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 255), 2)
            if res.pose_landmarks:
                pts = [(int(x1 + lm.x * (x2 - x1)), int(y1 + lm.y * (y2 - y1))) for lm in res.pose_landmarks.landmark]
                for a, b in EDGES:
                    col = (255, 160, 0) if a % 2 == 1 and b % 2 == 1 else \
                          (0, 140, 255) if a % 2 == 0 and b % 2 == 0 and a > 0 else (0, 255, 0)
                    cv2.line(img, pts[a], pts[b], col, 2)
                for p in pts[11:]:
                    cv2.circle(img, p, 3, (255, 255, 255), -1)
            v = cv2.resize(img[vy1:vy2, vx1:vx2], (ow, oh))
            tag = f"{title}  f{f:03d}" + ("  SWING_START" if f == swing_frame else "") + \
                  ("" if res.pose_landmarks else "  NO POSE")
            cv2.rectangle(v, (0, 0), (ow, 34), (0, 0, 0), -1)
            cv2.putText(v, tag, (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 0, 255) if f == swing_frame else (255, 255, 255), 2)
            out.write(v)
            f += 1
    cap.release()
    out.release()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--overlay", action="store_true", help="2D 뼈대 확인 영상도 저장 (data/test_check/)")
    args = parser.parse_args()

    TEST_KP_DIR.mkdir(parents=True, exist_ok=True)
    clips = pd.read_csv(TEST_CSV, encoding="utf-8-sig")
    for _, row in clips.iterrows():
        name = row["video_id"]
        video_path, _ = p1.download_youtube(row["source_url"], row["label"], name)

        # 1) 구간을 30fps로 잘라 clip_videos에 저장 (p1과 같음)
        clip_path = os.path.join(p1.CLIP_VIDEO_DIR, row["label"], f"{name}.mp4")
        n = p1.cut_clip(video_path, row["start_sec"], row["end_sec"], clip_path)

        # 2) 같은 crop에서 키포인트 추출, 클립마다 새 Pose 모델 (p1.extract_3d_keypoints 내부)
        crop = (row["crop_x1"], row["crop_y1"], row["crop_x2"], row["crop_y2"])
        p1.extract_3d_keypoints(clip_path, str(TEST_KP_DIR), name, crop=crop)

        # 3) 검출 프레임 확인
        data = np.load(TEST_KP_DIR / f"{name}.npz", allow_pickle=True)["data"]
        detected = set(np.unique(data[:, 0]).astype(int)) if len(data) else set()
        missing = sorted(set(range(n)) - detected)
        s = int(round((row["swing_start_sec"] - row["start_sec"]) * FPS))
        print(f"{name}: {row['start_sec']}~{row['end_sec']}s, crop {crop} → 클립 {n}프레임, "
              f"검출 {len(detected)}/{n}, 빠진 프레임 {missing if missing else '없음'}, 스윙 프레임 {s}")

        if args.overlay:
            CHECK_DIR.mkdir(parents=True, exist_ok=True)
            save_overlay(clip_path, crop, CHECK_DIR / f"{name}_overlay.mp4", name, s)
            print(f"  확인 영상 → data/test_check/{name}_overlay.mp4")


if __name__ == "__main__":
    main()
