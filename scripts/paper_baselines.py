"""仅训练两种基线，完整模型指标读取原论文报告。"""
import argparse
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score
)
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset, DataLoader
from datetime import datetime


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "reference_features"
REFERENCE = ROOT / "reference_results"
SAMPLES = {"XB10": "xb10-TDI.xlsx", "LHJ2": "LHJ-TDI6.xlsx"}
DATE_COL_INDEX = 0

# 第1—6列为模型特征：
# # DGR、DGRV、TDI_A、TDI_V、TDI_F、TDI_E
FEATURE_INDICES = [1, 2, 3, 4, 5, 6]
# FEATURE_INDICES = [1, 2]

# 默认最后一列为label
LABEL_COL_INDEX = -1

# 时间窗口：前5 d + 目标日 + 后3 d
LEFT_WINDOW = 5
RIGHT_WINDOW = 3
TOTAL_WINDOW = LEFT_WINDOW + RIGHT_WINDOW + 1

# 模型训练参数
HIDDEN_SIZE = 32
BATCH_SIZE = 16
MAX_EPOCHS =100
LEARNING_RATE = 0.001

# 前70%训练，后30%验证
VALIDATION_SIZE = 0.3

# 早停参数
PATIENCE = 10
MIN_DELTA = 1e-4

# 二分类阈值
CLASSIFICATION_THRESHOLD = 0.5

# 随机种子
RANDOM_SEED =42


def set_seed(seed: int = 42) -> None:
    """固定随机种子，提高实验可重复性。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_date_segments(
    dates: pd.Series
) -> np.ndarray:
    """
    根据日期连续性划分时间段。

    相邻日期相差1 d，视为同一连续时间段；
    日期间隔超过1 d，则划分到新的时间段。

    该处理可避免LHJ2中：
    某年11月 → 次年6月
    被错误视为相邻日期。
    """
    dates = pd.to_datetime(dates).reset_index(drop=True)

    day_diff = dates.diff().dt.days

    new_segment = (
        day_diff.isna() |
        (day_diff != 1)
    )

    segment_ids = (
        new_segment.cumsum()
        .to_numpy(dtype=int)
    )

    return segment_ids


def build_sliding_window(
    X: np.ndarray,
    y: np.ndarray,
    dates: pd.Series,
    left_window: int = 5,
    right_window: int = 3
) -> tuple[np.ndarray, np.ndarray]:
    """
    按日期连续段分别构造滑动窗口。

    对每个目标日：
    - 使用前left_window天；
    - 使用目标日；
    - 使用后right_window天。

    在一个连续日期段的首尾位置：
    - 左侧不足时，重复该段第一天；
    - 右侧不足时，重复该段最后一天。

    不允许时间窗口跨越不同年份或日期断点。
    """
    if len(X) != len(y) or len(X) != len(dates):
        raise ValueError(
            "X、y和dates长度不一致："
            f"X={len(X)}, y={len(y)}, "
            f"dates={len(dates)}"
        )

    expected_window = (
        left_window + right_window + 1
    )

    segment_ids = get_date_segments(dates)

    X_seq = []
    y_seq = []

    for segment_id in np.unique(segment_ids):

        segment_indices = np.where(
            segment_ids == segment_id
        )[0]

        X_segment = X[segment_indices]
        y_segment = y[segment_indices]

        segment_length = len(X_segment)

        for local_i in range(segment_length):

            start = local_i - left_window
            end = local_i + right_window + 1

            window_parts = []

            # 左侧填充
            if start < 0:
                left_pad_length = -start

                left_pad = np.repeat(
                    X_segment[0:1],
                    left_pad_length,
                    axis=0
                )

                window_parts.append(left_pad)

                actual_start = 0
            else:
                actual_start = start

            # 中间真实数据
            actual_end = min(
                end,
                segment_length
            )

            window_parts.append(
                X_segment[actual_start:actual_end]
            )

            # 右侧填充
            if end > segment_length:
                right_pad_length = (
                    end - segment_length
                )

                right_pad = np.repeat(
                    X_segment[-1:],
                    right_pad_length,
                    axis=0
                )

                window_parts.append(right_pad)

            window = np.vstack(window_parts)

            if len(window) != expected_window:
                raise RuntimeError(
                    "窗口长度错误："
                    f"期望{expected_window}，"
                    f"实际{len(window)}"
                )

            X_seq.append(window)
            y_seq.append(y_segment[local_i])

    return (
        np.asarray(X_seq, dtype=np.float32),
        np.asarray(y_seq, dtype=np.int64)
    )


class TimeSeriesDataset(Dataset):

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray
    ):
        self.X = torch.tensor(
            X,
            dtype=torch.float32
        )

        self.y = torch.tensor(
            y,
            dtype=torch.long
        )

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(
        self,
        index: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.X[index], self.y[index]


class RecurrentBaseline(nn.Module):
    def __init__(self, input_dim, hidden_size, bidirectional):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_size, num_layers=2, batch_first=True,
                            dropout=0.2, bidirectional=bidirectional)
        self.dropout = nn.Dropout(0.3)
        self.classifier = nn.Linear(hidden_size * (2 if bidirectional else 1), 2)

    def forward(self, x):
        sequence, _ = self.lstm(x)
        return self.classifier(self.dropout(sequence.mean(dim=1)))



def train_baseline(sample, name, output):
    set_seed(RANDOM_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    DATA_PATH = DATA_DIR / SAMPLES[sample]
    slug = sample.lower()
    output.mkdir(parents=True)
    MODEL_PATH = output / "best.pth"
    HISTORY_PATH = output / "training_history.csv"
    REPORT_PATH = output / f"{slug}_classification_report.csv"
    SCALER_PATH = output / "scaler.pkl"
    RESULT_CSV_PATH = output / f"{slug}_validation_daily_probability.csv"
    print(f"训练 {sample} / {name}，设备 {device}", flush=True)

    df = pd.read_excel(DATA_PATH)

    if len(df.columns) < 8:
        raise ValueError(
            "Excel列数不足。程序默认至少包含："
            "日期、6个特征和标签列。"
        )

    date_col = df.columns[DATE_COL_INDEX]
    feature_cols = list(df.columns[FEATURE_INDICES])
    label_col = df.columns[LABEL_COL_INDEX]

    print(f"日期列：{date_col}")
    print(f"使用特征列：{feature_cols}")
    print(f"标签列：{label_col}")
    print(f"特征维度：{len(feature_cols)}")

    # 日期转换
    df[date_col] = pd.to_datetime(
        df[date_col],
        errors="coerce"
    )

    if df[date_col].isna().any():
        bad_rows = df.index[df[date_col].isna()].tolist()

        raise ValueError(
            f"日期列存在无法解析的值，对应行号：{bad_rows[:10]}"
        )

    # 按日期排序
    df = (
        df.sort_values(date_col)
        .reset_index(drop=True)
    )

    # 检查特征缺失值
    if df[feature_cols].isna().any().any():
        missing = df[feature_cols].isna().sum()
        missing = missing[missing > 0]

        raise ValueError(
            "特征列存在缺失值：\n"
            f"{missing}"
        )

    # 标签转换
    df[label_col] = df[label_col].astype(int)

    unique_labels = set(df[label_col].unique())

    if not unique_labels.issubset({0, 1}):
        raise ValueError(
            f"标签只能包含0和1，当前标签值为："
            f"{sorted(unique_labels)}"
        )

    print(f"总记录数：{len(df)}")
    print(
        "标签分布：",
        df[label_col].value_counts().sort_index().to_dict()
    )


    # =========================================================
    # 4. 按时间顺序划分训练集和验证集
    # =========================================================

    split_idx = int(
        len(df) * (1 - VALIDATION_SIZE)
    )

    if split_idx <= 0 or split_idx >= len(df):
        raise ValueError("训练集和验证集划分失败。")

    df_train = df.iloc[:split_idx].copy()
    df_val = df.iloc[split_idx:].copy()

    print("\n数据集划分：")
    print(
        f"训练集：{len(df_train)}条，"
        f"{df_train[date_col].min().date()} 至 "
        f"{df_train[date_col].max().date()}"
    )
    print(
        f"验证集：{len(df_val)}条，"
        f"{df_val[date_col].min().date()} 至 "
        f"{df_val[date_col].max().date()}"
    )

    print(
        "训练集标签分布：",
        df_train[label_col]
        .value_counts()
        .sort_index()
        .to_dict()
    )
    print(
        "验证集标签分布：",
        df_val[label_col]
        .value_counts()
        .sort_index()
        .to_dict()
    )


    # =========================================================
    # 5. 特征标准化
    # =========================================================

    scaler = StandardScaler()

    # 只使用训练集拟合StandardScaler
    scaler.fit(df_train[feature_cols])

    X_train_raw = scaler.transform(
        df_train[feature_cols]
    )

    X_val_raw = scaler.transform(
        df_val[feature_cols]
    )

    y_train_raw = (
        df_train[label_col]
        .to_numpy(dtype=int)
    )

    y_val_raw = (
        df_val[label_col]
        .to_numpy(dtype=int)
    )

    train_dates = (
        df_train[date_col]
        .reset_index(drop=True)
    )

    val_dates = (
        df_val[date_col]
        .reset_index(drop=True)
    )

    X_train, y_train = build_sliding_window(
        X=X_train_raw,
        y=y_train_raw,
        dates=train_dates,
        left_window=LEFT_WINDOW,
        right_window=RIGHT_WINDOW
    )

    X_val, y_val = build_sliding_window(
        X=X_val_raw,
        y=y_val_raw,
        dates=val_dates,
        left_window=LEFT_WINDOW,
        right_window=RIGHT_WINDOW
    )

    train_dataset = TimeSeriesDataset(
        X_train,
        y_train
    )

    val_dataset = TimeSeriesDataset(
        X_val,
        y_val
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    model = RecurrentBaseline(len(feature_cols), HIDDEN_SIZE, bidirectional=(name == "BiLSTM")).to(device)

    class_counts = np.bincount(
        y_train,
        minlength=2
    )

    if np.any(class_counts == 0):
        raise ValueError(
            "训练集中至少有一个类别没有样本："
            f"{class_counts}"
        )

    class_weights = (
        len(y_train) /
        (2 * class_counts)
    )

    class_weights_tensor = torch.tensor(
        class_weights,
        dtype=torch.float32,
        device=device
    )

    print(
        "\n训练集类别数量：",
        class_counts
    )
    print(
        "类别权重：",
        class_weights
    )

    criterion = nn.CrossEntropyLoss(
        weight=class_weights_tensor
    )

    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )


    # =========================================================
    # 11. 训练：使用TC类别F1早停
    # =========================================================

    best_val_f1 = -1.0
    best_epoch = 0
    early_stop_counter = 0

    history = {
        "epoch": [],
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": [],
        "val_tc_f1": []
    }

    for epoch in range(1, MAX_EPOCHS + 1):

        # -------------------------
        # 训练阶段
        # -------------------------
        model.train()

        train_loss_sum = 0.0
        train_correct = 0
        train_total = 0

        for batch_X, batch_y in train_loader:

            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad()

            logits = model(batch_X)

            loss = criterion(
                logits,
                batch_y
            )

            loss.backward()
            optimizer.step()

            train_loss_sum += (
                loss.item() *
                batch_X.size(0)
            )

            predictions = logits.argmax(dim=1)

            train_correct += (
                predictions == batch_y
            ).sum().item()

            train_total += batch_X.size(0)

        train_loss = (
            train_loss_sum /
            train_total
        )

        train_accuracy = (
            train_correct /
            train_total
        )

        # -------------------------
        # 验证阶段
        # -------------------------
        model.eval()

        val_loss_sum = 0.0
        val_correct = 0
        val_total = 0

        val_predictions = []
        val_targets = []

        with torch.no_grad():

            for batch_X, batch_y in val_loader:

                batch_X = batch_X.to(device)
                batch_y = batch_y.to(device)

                logits = model(batch_X)

                loss = criterion(
                    logits,
                    batch_y
                )

                predictions = logits.argmax(dim=1)

                val_loss_sum += (
                    loss.item() *
                    batch_X.size(0)
                )

                val_correct += (
                    predictions == batch_y
                ).sum().item()

                val_total += batch_X.size(0)

                val_predictions.extend(
                    predictions
                    .cpu()
                    .numpy()
                    .tolist()
                )

                val_targets.extend(
                    batch_y
                    .cpu()
                    .numpy()
                    .tolist()
                )

        val_loss = (
            val_loss_sum /
            val_total
        )

        val_accuracy = (
            val_correct /
            val_total
        )

        val_tc_f1 = f1_score(
            val_targets,
            val_predictions,
            pos_label=1,
            zero_division=0
        )

        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(
            train_accuracy
        )
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(
            val_accuracy
        )
        history["val_tc_f1"].append(
            val_tc_f1
        )

        print(
            f"Epoch {epoch:02d} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_accuracy:.4f} | "
            f"TC F1: {val_tc_f1:.4f}"
        )

        # -------------------------
        # 早停与最佳模型保存
        # -------------------------
        if val_tc_f1 > best_val_f1 + MIN_DELTA:

            best_val_f1 = val_tc_f1
            best_epoch = epoch
            early_stop_counter = 0

            torch.save(
                model.state_dict(),
                MODEL_PATH
            )

            print(
                f"  保存最佳模型："
                f"TC F1 = {best_val_f1:.4f}"
            )

        else:
            early_stop_counter += 1

            print(
                f"  TC F1未提升，"
                f"counter = "
                f"{early_stop_counter}/{PATIENCE}"
            )

            if early_stop_counter >= PATIENCE:

                print(
                    f"\nEarly stopping at "
                    f"epoch {epoch}"
                )

                break


    print("\n训练完成")
    print(f"最佳Epoch：{best_epoch}")
    print(f"最佳验证集TC F1：{best_val_f1:.4f}")


    # =========================================================
    # 12. 保存训练历史和StandardScaler
    # =========================================================

    history_df = pd.DataFrame(history)

    history_df.to_csv(
        HISTORY_PATH,
        index=False,
        encoding="utf-8-sig"
    )

    joblib.dump(
        scaler,
        SCALER_PATH
    )

    print(f"模型已保存：{MODEL_PATH}")
    print(f"StandardScaler已保存：{SCALER_PATH}")
    print(f"训练历史已保存：{HISTORY_PATH}")


    # =========================================================
    # 13. 加载最佳模型并生成验证集概率
    # =========================================================

    model.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location=device
        )
    )

    model.eval()

    all_predictions = []
    all_targets = []
    all_tc_probabilities = []

    with torch.no_grad():

        for batch_X, batch_y in val_loader:

            batch_X = batch_X.to(device)

            logits = model(batch_X)

            probabilities = torch.softmax(
                logits,
                dim=1
            )

            tc_probabilities = probabilities[:, 1]

            # 默认阈值0.5
            predictions = (
                tc_probabilities >=
                CLASSIFICATION_THRESHOLD
            ).long()

            all_tc_probabilities.extend(
                tc_probabilities
                .cpu()
                .numpy()
                .tolist()
            )

            all_predictions.extend(
                predictions
                .cpu()
                .numpy()
                .tolist()
            )

            all_targets.extend(
                batch_y
                .numpy()
                .tolist()
            )

    all_targets = np.asarray(
        all_targets,
        dtype=int
    )

    all_predictions = np.asarray(
        all_predictions,
        dtype=int
    )

    all_tc_probabilities = np.asarray(
        all_tc_probabilities,
        dtype=float
    )


    # =========================================================
    # 14. 分类报告与混淆矩阵
    # =========================================================

    print("\n--- Final Classification Report ---")

    report_text = classification_report(
        all_targets,
        all_predictions,
        labels=[0, 1],
        target_names=["Non-TC", "TC"],
        digits=4,
        zero_division=0
    )

    print(report_text)

    report_dict = classification_report(
        all_targets,
        all_predictions,
        labels=[0, 1],
        target_names=["Non-TC", "TC"],
        output_dict=True,
        zero_division=0
    )

    report_df = (
        pd.DataFrame(report_dict)
        .transpose()
    )

    report_df.to_csv(
        REPORT_PATH,
        encoding="utf-8-sig"
    )

    cm = confusion_matrix(
        all_targets,
        all_predictions,
        labels=[0, 1]
    )

    print("\n" + "=" * 50)
    print(
        f"{'':<15}"
        f"{'预测=Non-TC':<16}"
        f"{'预测=TC':<12}"
    )
    print(
        f"{'真实=Non-TC':<15}"
        f"{cm[0, 0]:<16}"
        f"{cm[0, 1]:<12}"
    )
    print(
        f"{'真实=TC':<15}"
        f"{cm[1, 0]:<16}"
        f"{cm[1, 1]:<12}"
    )
    print("=" * 50)


    # =========================================================
    # 15. 保存逐日验证结果
    # =========================================================

    if not (
        len(val_dates)
        == len(all_targets)
        == len(all_predictions)
        == len(all_tc_probabilities)
    ):
        raise ValueError(
            "日期、真实标签、预测类别和预测概率长度不一致："
            f"dates={len(val_dates)}, "
            f"targets={len(all_targets)}, "
            f"predictions={len(all_predictions)}, "
            f"probabilities={len(all_tc_probabilities)}"
        )

    result_df = pd.DataFrame({
        "date": val_dates,
        "true_label": all_targets,
        "tc_probability": all_tc_probabilities,
        "predicted_label": all_predictions
    })

    result_df["true_class"] = np.where(
        result_df["true_label"] == 1,
        "TC",
        "Non-TC"
    )

    result_df["predicted_class"] = np.where(
        result_df["predicted_label"] == 1,
        "TC",
        "Non-TC"
    )

    result_df.to_csv(
        RESULT_CSV_PATH,
        index=False,
        encoding="utf-8-sig"
    )


def main():
    parser = argparse.ArgumentParser(description="Verify the six recurrent-model rows of Table 3.")
    parser.add_argument("--retrain", action="store_true", help="Refit the LSTM and BiLSTM baselines.")
    parser.add_argument("--run-dir", type=Path, default=ROOT / "results" / "paper_baselines")
    args = parser.parse_args()
    run_dir = args.run_dir / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir.mkdir(parents=True)
    archive = REFERENCE / "paper_baselines"
    rows = []
    for sample in SAMPLES:
        slug = sample.lower()
        original = REFERENCE
        daily_file = f"{slug}_validation_daily_probability.csv"
        report_file = f"{slug}_classification_report.csv"
        attention_daily = original / f"{slug}_val_daily_probability.csv"
        original_days = pd.read_csv(attention_daily)[["date", "true_label"]]
        for name in ("LSTM", "BiLSTM", "BiLSTM-Attention"):
            if name == "BiLSTM-Attention":
                folder = original
                daily_path = attention_daily
                source = "原论文分类报告"
            else:
                folder = archive / sample / name
                if args.retrain:
                    folder = run_dir / sample / name
                    train_baseline(sample, name, folder)
                daily_path = folder / daily_file
                source = "新增对照实验"
            predictions = pd.read_csv(daily_path)
            pd.testing.assert_frame_equal(predictions[["date", "true_label"]], original_days)
            report = pd.read_csv(folder / report_file, index_col=0)
            metrics = [report.loc["accuracy", "precision"], *report.loc["TC", ["precision", "recall", "f1-score"]]]
            y = predictions["true_label"]
            pred = predictions["predicted_label"]
            check = classification_report(y, pred, labels=[0, 1], output_dict=True, zero_division=0)
            np.testing.assert_allclose(metrics, [check["accuracy"], *[check["1"][k] for k in ("precision", "recall", "f1-score")]])
            rows.append([sample, name, *metrics, source])
    summary = pd.DataFrame(rows, columns=["Sample", "Model", "Accuracy", "TC Precision", "TC Recall", "TC F1", "来源"])
    if not args.retrain:
        archived = pd.read_csv(archive / "validation_four_metrics.csv")
        pd.testing.assert_frame_equal(summary, archived)
    summary.to_csv(run_dir / "validation_four_metrics.csv", index=False, encoding="utf-8-sig")
    print(summary.to_string(index=False))
    print(run_dir)


if __name__ == "__main__":
    main()
