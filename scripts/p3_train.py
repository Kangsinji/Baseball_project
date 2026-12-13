
from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "dataset"
MODEL_DIR = ROOT / "checkpoints"
RESULTS_DIR = ROOT / "results"

BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001

SEED = 42                 # 최종 모델 학습 시드
CV_SEEDS = [42, 43, 44]   # --cv: 시드 3개
N_FOLDS = 5               # --cv: 클래스마다 클립 5개 → fold k = 각 클래스의 k번째 클립이 검증


# 1D-CNN 분류기 (Dropout·BatchNorm 없음)
#   입력 x: (B, 30, 99) = 30프레임 × (33관절 × xyz)
#   transpose → (B, 99, 30): 99개 숫자를 채널, 30프레임을 길이로 보고 시간축으로 합성곱
#   Conv1d(99→64, k=5) → ReLU → Conv1d(64→64, k=5) → ReLU : 연속 5프레임씩 보는 필터 (두 층 → 9프레임 범위)
#   AdaptiveMaxPool1d(1) → (B, 64) : 시간축 30칸 중 가장 강한 반응만 남김 → 스윙이 시퀀스 어디에 있든 같은 특징
#   Linear(64 → 3)
class ActionCNN1D(nn.Module):
    def __init__(self, in_channels=99, num_classes=3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(64, 64, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.AdaptiveMaxPool1d(1),
        )
        self.classifier = nn.Linear(64, num_classes)

    def forward(self, x):
        x = x.transpose(1, 2)              # (B, 30, 99) → (B, 99, 30)
        x = self.features(x).squeeze(-1)   # (B, 64, 1) → (B, 64)
        return self.classifier(x)


def load_dataset():
    X = np.load(DATA_DIR / "X.npy")
    y = np.load(DATA_DIR / "y.npy")
    clips = np.load(DATA_DIR / "clip.npy")
    with open(DATA_DIR / "labels.json", encoding="utf-8") as f:
        labels = json.load(f)
    class_names = sorted(labels, key=labels.get)
    return X, y, clips, class_names


def train(X_train, y_train, num_classes, seed, X_eval=None, log=None):
    """
    시드 고정 → DataLoader(shuffle) → 모델 생성 → Adam 순서로 학습하고 마지막 에포크 모델을 반환.
    log를 주면 에포크마다 train loss(배치 평균)와 train acc(에포크 끝에 학습 데이터 전체로 잰 값)를 기록.
    """
    torch.manual_seed(seed)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_train), torch.tensor(y_train)),
        batch_size=BATCH_SIZE, shuffle=True
    )

    model = ActionCNN1D(num_classes=num_classes).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    for epoch in range(EPOCHS):

        # Training
        model.train()
        batch_losses = []

        for X, y in train_loader:
            X, y = X.to(device), y.to(device)

            optimizer.zero_grad()

            loss = criterion(model(X), y)

            loss.backward()
            optimizer.step()

            batch_losses.append(loss.item())

        if log is not None:
            # 기록용 평가: eval + no_grad (난수·가중치에 영향 없음)
            model.eval()
            with torch.no_grad():
                logits = model(torch.tensor(X_train).to(device))
                train_acc = (logits.argmax(1).cpu().numpy() == y_train).mean()
            log(epoch + 1, float(np.mean(batch_losses)), float(train_acc))

    model.eval()
    return model


def predict(model, X):
    device = next(model.parameters()).device
    with torch.no_grad():
        return model(torch.tensor(X).to(device)).argmax(1).cpu().numpy()


def save_confusion(cm, class_names, title, path):
    fig, ax = plt.subplots(figsize=(5.2, 4.6), dpi=150)
    ax.imshow(cm, cmap="Blues", vmin=0)
    ax.set_xticks(range(len(class_names)), class_names)
    ax.set_yticks(range(len(class_names)), class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title, fontsize=10)
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=12,
                    color="white" if cm[i, j] > cm.max() / 2 else "#222222")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def cross_validate():
    """클립 단위 5-fold × 시드 3개, 마지막 에포크(30) 모델로 검증"""
    X, y, clips, class_names = load_dataset()
    K = len(class_names)

    # 클래스마다 클립 이름순 정렬 → fold k = 각 클래스의 k번째 클립
    class_clips = {c: sorted(set(clips[y == i])) for i, c in enumerate(class_names)}
    for c, names in class_clips.items():
        if len(names) != N_FOLDS:
            raise RuntimeError(f"{c}: {len(names)} clips (need {N_FOLDS})")

    rows = []
    cms = {s: np.zeros((K, K), dtype=int) for s in CV_SEEDS}

    for seed in CV_SEEDS:
        for k in range(N_FOLDS):
            val_names = [class_clips[c][k] for c in class_names]
            val_mask = np.isin(clips, val_names)

            # X는 클래스 → 클립 → 시작 프레임 순서로 저장되어 있어서 마스크로 골라도 순서가 유지됨
            X_train, y_train = X[~val_mask], y[~val_mask]
            X_val, y_val = X[val_mask], y[val_mask]

            model = train(X_train, y_train, K, seed)
            pred = predict(model, X_val)

            np.add.at(cms[seed], (y_val, pred), 1)
            acc = (pred == y_val).mean()
            rows.append({"seed": seed, "fold": k, "val_clips": " ".join(val_names),
                         "n_val": len(y_val), "correct": int((pred == y_val).sum()), "acc": acc})
            print(f"seed {seed} fold {k}: acc {acc:.3f} ({(pred == y_val).sum()}/{len(y_val)})  val = {', '.join(val_names)}")

    # 시드별 전체 정확도 (5개 fold 검증 예측을 모아서)
    df = pd.DataFrame(rows)
    overall = {s: np.trace(cms[s]) / cms[s].sum() for s in CV_SEEDS}
    ov = np.array(list(overall.values()))

    print(f"\n=== fold × seed validation accuracy (last epoch {EPOCHS}) ===")
    print(df.pivot(index="fold", columns="seed", values="acc").to_string(float_format="{:.3f}".format))
    print("Overall: " + "  ".join(f"seed {s}: {overall[s]:.3f}" for s in CV_SEEDS))
    print(f"Mean ± std (3 seeds, ddof=1): {ov.mean() * 100:.1f} ± {ov.std(ddof=1) * 100:.1f}%")

    print("\n=== Recall per class (mean ± std over seeds) ===")
    for i, c in enumerate(class_names):
        r = np.array([cms[s][i, i] / cms[s][i].sum() for s in CV_SEEDS])
        print(f"  {c:12s} {r.mean():.3f} ± {r.std(ddof=1):.3f}  (n={cms[CV_SEEDS[0]][i].sum()})")

    cm_all = sum(cms[s] for s in CV_SEEDS)
    acc_all = np.trace(cm_all) / cm_all.sum()
    print(f"\n=== Confusion matrix, 3 seeds pooled (n={cm_all.sum()}, acc {acc_all:.3f}) — rows = true ===")
    print(pd.DataFrame(cm_all, index=class_names, columns=class_names).to_string())

    # 저장
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary = [{"seed": s, "fold": "all", "val_clips": "", "n_val": int(cms[s].sum()),
                "correct": int(np.trace(cms[s])), "acc": overall[s]} for s in CV_SEEDS]
    summary.append({"seed": "mean±std", "fold": "all", "val_clips": "", "n_val": "", "correct": "",
                    "acc": f"{ov.mean():.4f}±{ov.std(ddof=1):.4f}"})
    pd.concat([df, pd.DataFrame(summary)]).to_csv(RESULTS_DIR / "cv_results.csv", index=False,
                                                  encoding="utf-8-sig", float_format="%.4f")
    save_confusion(cm_all, class_names,
                   f"1D-CNN 5-fold CV, seeds {'+'.join(map(str, CV_SEEDS))} pooled (n={cm_all.sum()}, acc {acc_all:.3f})",
                   RESULTS_DIR / "cv_confusion.png")
    print("\nSaved → results/cv_results.csv, results/cv_confusion.png")


def main():
    """데이터 전체로 최종 모델 학습 (검증 없음) → checkpoints/final_cnn1d.pth"""
    X, y, clips, class_names = load_dataset()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    print(f"Train: {len(X)} sequences from {len(set(clips))} clips, X {X.shape}")
    print("Classes:", class_names)

    def log(epoch, loss, acc):
        print(f"Epoch {epoch:02d}/{EPOCHS} | Train Loss: {loss:.4f} | Train Acc: {acc:.3f}")

    model = train(X, y, len(class_names), SEED, log=log)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    config = {"model": "ActionCNN1D", "in_channels": 99, "seq_length": X.shape[1],
              "window": "swing", "swing_stride": 5, "fps": 30, "normalize": "none",
              "epochs": EPOCHS, "batch_size": BATCH_SIZE, "lr": LEARNING_RATE,
              "optimizer": "Adam", "loss": "CrossEntropy", "seed": SEED,
              "train_clips": sorted(set(clips.tolist())), "n_train_seq": int(len(X))}
    torch.save({"state_dict": model.cpu().state_dict(), "classes": class_names, "config": config},
               MODEL_DIR / "final_cnn1d.pth")

    print("\nTraining completed.")
    print("Saved → checkpoints/final_cnn1d.pth")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cv", action="store_true",
                        help="clip-level 5-fold cross-validation × seeds 42, 43, 44")
    args = parser.parse_args()

    if args.cv:
        cross_validate()
    else:
        main()
