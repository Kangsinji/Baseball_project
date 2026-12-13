
# scripts/p4_predict.py — 최종 모델(1D-CNN, E3 방식) 테스트 예측
#   모델  : p3_train.ActionCNN1D + checkpoints/final_cnn1d.pth (체크포인트에 저장된 클래스 순서 사용)
#   입력  : data/test_dataset/X_test.npy, y_test.npy, clip_test.npy (p2_create_dataset.py 출력)
#   예측  : 시퀀스(창)별 softmax 확률 → 클립마다 창 확률 평균의 argmax (템플릿과 같은 방식)
#   출력  : results/test/test_seq_preds.csv, test_clip_preds.csv, test_confusion.png(시퀀스 단위), test_log.txt
#   --show <video_id> : data/test_keypoints/<video_id>.npz 전체 동작을 PoseViser로 재생 + 예측 선수·확률 표시
#   --unity           : export_unity_csv로 data/output/<video_id>_<예측>.csv 저장
#   --video           : 데모 영상 results/test/demo.mp4 (1280x720, 30fps, H.264) + 보고서용 캡처 3장
#                       다시 예측한 확률이 저장된 results/test/test_seq_preds.csv와 다르면 영상을 만들지 않고 멈춤
#                       (--video 일 때는 results/test의 기존 결과 파일을 다시 쓰지 않음)
# 실행: C:\mp_ai_ml\python.exe scripts/p4_predict.py [--show KimDoyoung_t01] [--unity] [--video]

from pathlib import Path
import re
import sys
import argparse
import subprocess

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent

# 프로젝트 루트와 scripts 폴더 등록
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from p3_train import ActionCNN1D                                   # 최종 모델 (p3에서 학습한 것과 같은 클래스)
from p2_create_dataset import load_test_swing_seqs                # 시퀀스 시작 프레임 (p2와 같은 함수)

MODEL_PATH = ROOT / "checkpoints" / "final_cnn1d.pth"
TEST_DIR = ROOT / "data" / "test_dataset"
TEST_CSV = ROOT / "data" / "test_clips.csv"
TEST_KP_DIR = ROOT / "data" / "test_keypoints"
RESULTS_DIR = ROOT / "results" / "test"

SEQ_LENGTH = 30


def save_confusion(cm, classes, title, path):
    """혼동 행렬 그림 (행 = 정답, 열 = 예측)"""
    fig, ax = plt.subplots(figsize=(5.2, 4.6), dpi=150)
    ax.imshow(cm, cmap="Blues", vmin=0)
    ax.set_xticks(range(len(classes)), classes)
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title, fontsize=10)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=12,
                    color="white" if cm[i, j] > cm.max() / 2 else "#222222")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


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


def export_unity_csv(motion, output_path):
    """
    motion: (T, 33, 3)
    output: Unity-compatible CSV
    """
    rows = []

    T, n_bones, _ = motion.shape

    for t in range(T):
        for b in range(n_bones):
            x, y, z = motion[t, b]
            rows.append([t, b, x, y, z, 1.0])

    df = pd.DataFrame(
        rows,
        columns=[
            "frame", "landmark",
            "x", "y", "z", "visibility"
        ]
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    print(f"Unity CSV saved: {output_path}")


# =====================================================================
# --video : 데모 영상
# =====================================================================
VIDEO_W, VIDEO_H, VIDEO_FPS = 1280, 720, 30
DEMO_ORDER = ["YangEuiji", "NohSihwan", "KimDoyoung"]                 # 재생 순서
KOR = {"YangEuiji": "양의지", "NohSihwan": "노시환", "KimDoyoung": "김도영"}
FONT_PATH = "C:/Windows/Fonts/malgun.ttf"
FONT_BOLD_PATH = "C:/Windows/Fonts/malgunbd.ttf"
SYMBOL_FONT_PATH = "C:/Windows/Fonts/seguisym.ttf"                     # malgun에 없는 ✓ ✗
SOURCE_TEXT = "영상 출처: KBO 중계 하이라이트 (YouTube) · 학습 미사용 테스트 영상"
BG = (18, 18, 22)
WHITE, GRAY, DARK = (240, 240, 240), (150, 150, 155), (60, 60, 66)
GREEN, RED = (70, 200, 90), (235, 60, 60)
VIEW_TOP, VIEW_H = 60, 570                                            # 확대한 타자 화면 위치·높이
_font_cache = {}


def _font(size, bold=False, symbol=False):
    key = (size, bold, symbol)
    if key not in _font_cache:
        from PIL import ImageFont
        path = SYMBOL_FONT_PATH if symbol else (FONT_BOLD_PATH if bold else FONT_PATH)
        _font_cache[key] = ImageFont.truetype(path, size)
    return _font_cache[key]


def draw_text(draw, x, y, text, size, fill, bold=False, align="left"):
    """한글은 맑은 고딕, ✓ ✗는 Segoe UI Symbol. y는 글자 기준선(baseline)"""
    runs = []
    for ch in text:
        sym = ch in "✓✗"
        if runs and runs[-1][1] == sym:
            runs[-1][0] += ch
        else:
            runs.append([ch, sym])
    fonts = [_font(size, bold, sym) for _, sym in runs]
    widths = [f.getlength(s) for (s, _), f in zip(runs, fonts)]
    x -= sum(widths) / 2 if align == "center" else sum(widths) if align == "right" else 0
    for (s, _), f, w in zip(runs, fonts, widths):
        draw.text((x, y), s, font=f, fill=fill, anchor="ls")
        x += w


def new_canvas():
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (VIDEO_W, VIDEO_H), BG)
    return img, ImageDraw.Draw(img)


def finish(img, draw, border=None):
    """맨 아래 출처 자막 (+ 틀린 장면은 화면 테두리 빨강) → RGB numpy"""
    draw_text(draw, VIDEO_W / 2, VIDEO_H - 19, SOURCE_TEXT, 16, GRAY, align="center")
    if border is not None:
        draw.rectangle([0, 0, VIDEO_W - 1, VIDEO_H - 1], outline=border, width=8)
    return np.asarray(img)


def text_card(lines):
    """lines: [(text, size, color, bold)] 를 화면 가운데에"""
    img, draw = new_canvas()
    total = sum(int(s * 1.6) for _, s, _, _ in lines)
    y = (VIDEO_H - total) / 2
    for text, size, color, bold in lines:
        y += int(size * 1.6)
        draw_text(draw, VIDEO_W / 2, y - int(size * 0.45), text, size, color, bold, align="center")
    return finish(img, draw)


def pose_view_frames(clip_path, crop):
    """p1_create_test_keypoints.save_overlay와 같은 Pose 설정·crop으로 2D 뼈대를 그린 확대 화면 (디버그 글자 없음)
    반환: 프레임별 RGB 이미지 (높이 VIEW_H)"""
    import cv2
    from p1_create_test_keypoints import p1, EDGES                    # p1.mp_pose, 뼈대 연결
    cap = cv2.VideoCapture(str(clip_path))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    x1, y1, x2, y2 = int(crop[0] * w), int(crop[1] * h), int(crop[2] * w), int(crop[3] * h)
    vx1, vy1 = max(0, x1 - int(0.06 * w)), max(0, y1 - int(0.04 * h))     # save_overlay와 같은 여백
    vx2, vy2 = min(w, x2 + int(0.06 * w)), min(h, y2 + int(0.04 * h))
    scale = VIEW_H / (vy2 - vy1)
    vw = int(round((vx2 - vx1) * scale))
    frames = []
    with p1.mp_pose.Pose(static_image_mode=False, model_complexity=2, smooth_landmarks=True,
                         enable_segmentation=False, min_detection_confidence=0.5,
                         min_tracking_confidence=0.5) as pose:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            res = pose.process(cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2RGB))
            v = cv2.resize(frame[vy1:vy2, vx1:vx2], (vw, VIEW_H), interpolation=cv2.INTER_CUBIC)
            if res.pose_landmarks:
                pts = [(int(round((x1 + lm.x * (x2 - x1) - vx1) * scale)),
                        int(round((y1 + lm.y * (y2 - y1) - vy1) * scale))) for lm in res.pose_landmarks.landmark]
                for a, b in EDGES:
                    col = (255, 160, 0) if a % 2 == 1 and b % 2 == 1 else \
                          (0, 140, 255) if a % 2 == 0 and b % 2 == 0 and a > 0 else (0, 255, 0)
                    cv2.line(v, pts[a], pts[b], col, 3, cv2.LINE_AA)
                for p in pts[11:]:
                    cv2.circle(v, p, 4, (255, 255, 255), -1, cv2.LINE_AA)
            frames.append(cv2.cvtColor(v, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames


def check_against_saved(seq_df, class_names):
    """다시 예측한 시퀀스 결과가 저장된 test_seq_preds.csv와 같은지 (확률은 저장 형식인 소수 4자리로 비교)"""
    saved = pd.read_csv(RESULTS_DIR / "test_seq_preds.csv", encoding="utf-8-sig")
    p_cols = [f"p_{n}" for n in class_names]
    cols = ["clip", "start_frame", "end_frame", "swing_frame", "true", "pred", "correct"] + p_cols
    same = len(saved) == len(seq_df) and \
        saved[cols].astype(str).reset_index(drop=True).equals(seq_df[cols].astype(str).reset_index(drop=True))
    diff = float(np.abs(saved[p_cols].values - seq_df[p_cols].values).max()) if len(saved) == len(seq_df) else None
    return same, diff, saved


class VideoOut:
    """H.264(libx264, yuv420p) mp4 — imageio-ffmpeg의 ffmpeg에 프레임을 넘김. 없으면 mp4v로 저장"""

    def __init__(self, path):
        self.path = path
        try:
            import imageio_ffmpeg
            ff = imageio_ffmpeg.get_ffmpeg_exe()
            self.proc = subprocess.Popen(
                [ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                 "-s", f"{VIDEO_W}x{VIDEO_H}", "-r", str(VIDEO_FPS), "-i", "-",
                 "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
                 "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)
            self.cv = None
            self.codec = "H.264 (libx264)"
        except ImportError:
            import cv2
            print("imageio-ffmpeg 없음 → mp4v로 저장 (Windows 기본 플레이어에서 안 열릴 수 있음, ffmpeg로 H.264 변환 필요)")
            self.proc = None
            self.cv = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), VIDEO_FPS, (VIDEO_W, VIDEO_H))
            self.codec = "mp4v"
        self.n = 0

    def write(self, rgb, times=1):
        for _ in range(times):
            if self.proc:
                self.proc.stdin.write(np.ascontiguousarray(rgb).tobytes())
            else:
                import cv2
                self.cv.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            self.n += 1

    def close(self):
        if self.proc:
            self.proc.stdin.close()
            if self.proc.wait() != 0:
                raise RuntimeError("ffmpeg 인코딩 실패")
        else:
            self.cv.release()


def save_png(rgb, path):
    from PIL import Image
    Image.fromarray(rgb).save(path)


def make_demo_video(seq_df, clip_df, class_names, log):
    from PIL import Image
    tc = pd.read_csv(TEST_CSV, encoding="utf-8-sig").set_index("video_id")
    clips = [c for lab in DEMO_ORDER for c in clip_df["clip"] if clip_df.set_index("clip").loc[c, "true"] == lab]
    out = VideoOut(RESULTS_DIR / "demo.mp4")
    shots = {}                                                         # 보고서용 캡처: (clip, 구간 번호) → 파일 이름
    shot_targets = {("YangEuiji_t01", 1): "demo_shot_correct.png",
                    ("KimDoyoung_t01", 1): "demo_shot_wrong_kim.png",
                    ("NohSihwan_t01", 6): "demo_shot_wrong_noh.png"}

    # 1. 시작 자막 3초
    out.write(text_card([("타격폼만 보고 KBO 타자 맞히기", 54, WHITE, True),
                         ("양의지 · 노시환 · 김도영", 34, GRAY, False)]), VIDEO_FPS * 3)

    for ci, clip in enumerate(clips, 1):
        r = tc.loc[clip]
        crow = clip_df.set_index("clip").loc[clip]
        true_kor = KOR[r["label"]]
        date = f"{r['season']}.{str(r['game']).split()[0]}"
        stadium = re.search(r"\((.+)\)", str(r["game"])).group(1)
        header = f"테스트 영상 {ci}/{len(clips)} · {date} {stadium}"
        log(f"  [{ci}/{len(clips)}] {clip}: {header}, 2D 뼈대 계산 중…")
        frames = pose_view_frames(ROOT / "data" / "clip_videos" / r["label"] / f"{clip}.mp4",
                                  (r["crop_x1"], r["crop_y1"], r["crop_x2"], r["crop_y2"]))

        # a. 제목 1.5초
        out.write(text_card([(header, 44, WHITE, True)]), int(VIDEO_FPS * 1.5))

        # b. 클립 전체 실제 속도 + 정답
        for fr in frames:
            img, draw = new_canvas()
            img.paste(Image.fromarray(fr), ((VIDEO_W - fr.shape[1]) // 2, VIEW_TOP))
            draw_text(draw, 40, 42, header, 24, WHITE)
            draw_text(draw, VIDEO_W - 40, 42, "실제 속도", 22, GRAY, align="right")
            draw_text(draw, VIDEO_W / 2, 676, f"정답: {true_kor}", 34, WHITE, True, align="center")
            out.write(finish(img, draw))

        # c. 스윙 구간: 시퀀스 6개를 0.5배속으로 차례로 (각 프레임 2번)
        sdf = seq_df[seq_df["clip"] == clip].reset_index(drop=True)
        for k, s in sdf.iterrows():
            correct = bool(s["correct"])
            color = GREEN if correct else RED
            p_pred = s[f"p_{s['pred']}"]
            for f in range(int(s["start_frame"]), int(s["end_frame"]) + 1):
                fr = frames[f]
                img, draw = new_canvas()
                vx = 360 - fr.shape[1] // 2
                img.paste(Image.fromarray(fr), (vx, VIEW_TOP))
                draw_text(draw, 40, 44, f"구간 {k + 1}/{len(sdf)}", 30, WHITE, True)
                draw_text(draw, VIDEO_W - 40, 42, f"{header} · 0.5배속", 22, GRAY, align="right")
                # 오른쪽: 세 선수 확률 막대 (양의지 · 노시환 · 김도영 순서)
                bx0, bw, bh = 860, 300, 40
                for j, lab in enumerate(DEMO_ORDER):
                    p = float(s[f"p_{lab}"])
                    y = 230 + j * 110
                    draw_text(draw, 700, y + 30, KOR[lab], 30, WHITE, True)
                    if lab == r["label"]:
                        draw_text(draw, 700, y + 62, "정답", 20, GRAY)
                    draw.rounded_rectangle([bx0, y, bx0 + bw, y + bh], radius=6, fill=DARK)
                    fill = color if lab == s["pred"] else GRAY
                    if p * bw >= 2:
                        draw.rounded_rectangle([bx0, y, bx0 + int(round(p * bw)), y + bh], radius=6, fill=fill)
                    draw_text(draw, bx0 + bw + 16, y + 30, f"{p:.2f}", 28, WHITE)
                mark = "✓" if correct else "✗"
                draw_text(draw, VIDEO_W / 2, 676, f"예측: {KOR[s['pred']]} ({p_pred:.2f}) {mark}", 34, color, True,
                          align="center")
                rgb = finish(img, draw, border=None if correct else RED)
                out.write(rgb, 2)
                key = (clip, k + 1)
                if key in shot_targets and f == int(s["start_frame"]) + 15 and key not in shots:
                    save_png(rgb, RESULTS_DIR / shot_targets[key])
                    shots[key] = shot_targets[key]

        # d. 결과 카드 2.5초
        ok = bool(crow["correct"])
        n_ok, n_all = crow["seq_correct"].split("/")
        out.write(text_card([(f"클립 예측: {KOR[crow['pred']]} (시퀀스 평균 {crow['prob']:.2f}) {'✓' if ok else '✗'}",
                              40, GREEN if ok else RED, True),
                             (f"구간 {n_all}개 중 {n_ok}개 맞힘", 32, WHITE, False)]), int(VIDEO_FPS * 2.5))

    out.close()
    return out, shots


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--show", metavar="VIDEO_ID", help="이 클립의 전체 동작을 PoseViser로 재생 (예: KimDoyoung_t01)")
    parser.add_argument("--unity", action="store_true", help="data/output/<video_id>_<예측>.csv 저장")
    parser.add_argument("--video", action="store_true", help="데모 영상 results/test/demo.mp4 + 캡처 3장")
    args = parser.parse_args()

    paths = [TEST_DIR / f for f in ("X_test.npy", "y_test.npy", "clip_test.npy")]
    if not all(p.exists() for p in paths):
        print("data/test_dataset/ 에 X_test.npy, y_test.npy, clip_test.npy가 없습니다. "
              "p2_create_dataset.py 먼저 실행하세요.")
        return

    lines = []

    def log(s=""):
        print(s)
        lines.append(s)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # Load trained model (클래스 순서는 체크포인트에 저장된 것)
    ckpt = torch.load(MODEL_PATH, map_location=device, weights_only=True)
    class_names = ckpt["classes"]
    model = ActionCNN1D(num_classes=len(class_names)).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    # Load test sequences
    X_test, y_test, clip_test = (np.load(p) for p in paths)

    # 클립별 시퀀스 시작 프레임 (p2_create_dataset.py와 같은 함수, test_clips.csv 기준)
    tc = pd.read_csv(TEST_CSV, encoding="utf-8-sig")
    clips_by_label = {}
    for r in tc.itertuples():
        clips_by_label.setdefault(r.label, []).append(r.video_id)
    seqs, meta = load_test_swing_seqs(TEST_CSV, TEST_KP_DIR, clips_by_label)
    clip_order = list(dict.fromkeys(clip_test.tolist()))           # X_test 안의 클립 순서
    starts = np.concatenate([meta[c]["starts"] for c in clip_order])
    recomputed = np.concatenate([seqs[c] for c in clip_order])
    if recomputed.shape != X_test.shape or recomputed.tobytes() != X_test.tobytes():
        raise RuntimeError("test_clips.csv로 다시 자른 시퀀스가 X_test.npy와 다름 → p2_create_dataset.py 다시 실행")

    # Predict
    with torch.no_grad():
        logits = model(torch.from_numpy(X_test).to(device))
        probabilities = torch.softmax(logits, dim=1).cpu().numpy()
    pred = probabilities.argmax(1)

    log(f"Model: {MODEL_PATH.relative_to(ROOT).as_posix()} (ActionCNN1D), classes {class_names}")
    log(f"Test: {len(X_test)} sequences from {len(clip_order)} clips, X {X_test.shape}")

    # ---- 시퀀스별
    seq_rows = []
    for i in range(len(X_test)):
        c = clip_test[i]
        seq_rows.append({"clip": c, "start_frame": int(starts[i]), "end_frame": int(starts[i]) + SEQ_LENGTH - 1,
                         "swing_frame": meta[c]["swing_frame"], "true": class_names[y_test[i]],
                         "pred": class_names[pred[i]], "correct": bool(pred[i] == y_test[i]),
                         **{f"p_{n}": round(float(probabilities[i, k]), 4) for k, n in enumerate(class_names)}})
    seq_df = pd.DataFrame(seq_rows)
    log("\n=== 시퀀스별 예측 ===")
    log(seq_df.drop(columns=["end_frame", "swing_frame"]).to_string(index=False))

    # ---- 클립별: 창(시퀀스) 확률 평균 (템플릿과 같은 방식)
    clip_rows = []
    for c in clip_order:
        m = clip_test == c
        avg_probabilities = probabilities[m].mean(0)
        predicted_id = int(avg_probabilities.argmax())
        true_id = int(y_test[m][0])
        clip_rows.append({"clip": c, "true": class_names[true_id], "pred": class_names[predicted_id],
                          "prob": round(float(avg_probabilities[predicted_id]), 4),
                          "correct": predicted_id == true_id,
                          "seq_correct": f"{int((pred[m] == true_id).sum())}/{int(m.sum())}",
                          **{f"avg_p_{n}": round(float(avg_probabilities[k]), 4) for k, n in enumerate(class_names)}})
    clip_df = pd.DataFrame(clip_rows)
    log("\n=== 클립별 예측 (창 확률 평균) ===")
    log(clip_df.to_string(index=False))

    seq_acc = float((pred == y_test).mean())
    clip_acc = float(clip_df["correct"].mean())
    log(f"\n시퀀스 단위 정확도: {seq_acc:.3f} ({int((pred == y_test).sum())}/{len(y_test)})")
    log(f"클립 단위 정확도  : {clip_acc:.3f} ({int(clip_df['correct'].sum())}/{len(clip_df)})")

    K = len(class_names)
    cm = np.zeros((K, K), dtype=int)
    np.add.at(cm, (y_test, pred), 1)
    log("\n시퀀스 단위 혼동 행렬 (행 = 정답):")
    log(pd.DataFrame(cm, index=class_names, columns=class_names).to_string())

    # ---- 데모 영상 (--video): 저장된 결과와 같은지 먼저 확인, 기존 결과 파일은 다시 쓰지 않음
    if args.video:
        same, diff, _ = check_against_saved(seq_df, class_names)
        log(f"\n저장된 results/test/test_seq_preds.csv와 비교: {'같음' if same else '다름'} "
            f"(확률 최대 차이 {diff})")
        if not same:
            log("다시 예측한 결과가 저장된 결과와 달라 데모 영상을 만들지 않고 멈춤")
            return
        log("데모 영상 만드는 중 → results/test/demo.mp4")
        out, shots = make_demo_video(seq_df, clip_df, class_names, log)
        log(f"저장 → results/test/demo.mp4 ({out.n}프레임, {out.n / VIDEO_FPS:.1f}초, {out.codec})")
        log(f"캡처 → {', '.join('results/test/' + v for v in shots.values())}")
        return

    # ---- 저장
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    seq_df.to_csv(RESULTS_DIR / "test_seq_preds.csv", index=False, encoding="utf-8-sig")
    clip_df.to_csv(RESULTS_DIR / "test_clip_preds.csv", index=False, encoding="utf-8-sig")
    save_confusion(cm, class_names, f"Test, 1D-CNN final, sequences (acc {seq_acc:.3f}, n={len(y_test)})",
                   RESULTS_DIR / "test_confusion.png")
    log("\n저장 → results/test/test_seq_preds.csv, test_clip_preds.csv, test_confusion.png, test_log.txt")
    (RESULTS_DIR / "test_log.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Export keypoints for Unity (--unity)
    if args.unity:
        for row in clip_rows:
            motion = load_raw_keypoints(TEST_KP_DIR / f"{row['clip']}.npz")
            export_unity_csv(motion, ROOT / "data" / "output" / f"{row['clip']}_{row['pred']}.csv")

    # PoseViser 재생 (--show)
    if args.show:
        row = next((r for r in clip_rows if r["clip"] == args.show), None)
        if row is None:
            print(f"--show: {args.show} 는 테스트 클립이 아님 ({clip_order})")
            return
        from utils.viser_test import PoseViser
        motion = load_raw_keypoints(TEST_KP_DIR / f"{args.show}.npz")

        vis = PoseViser(fps=30)

        vis.server.gui.add_text(
            "Clip",
            initial_value=f"{args.show} (정답 {row['true']})",
            disabled=True
        )

        vis.server.gui.add_text(
            "Predicted Batter",
            initial_value=row["pred"],
            disabled=True
        )

        vis.server.gui.add_number(
            "Confidence",
            initial_value=row["prob"],
            disabled=True
        )

        for n in class_names:
            vis.server.gui.add_number(f"P({n})", initial_value=row[f"avg_p_{n}"], disabled=True)

        vis.play_sequence(motion)


if __name__ == "__main__":
    main()
