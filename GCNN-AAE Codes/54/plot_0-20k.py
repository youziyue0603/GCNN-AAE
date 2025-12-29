import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# ======================================================
#  解析 log 文件（5 折 CV）
# ======================================================
def parse_cv_from_log(log_path):
    with open(log_path, "r", encoding="utf-8") as f:
        content = f.read()

    pattern = r"vir_num = (\d+).*?5 折交叉验证结果:(.*?)(?=实验|\Z)"
    matches = re.findall(pattern, content, re.S)

    rows = []
    for vir_num, table in matches:
        lines = table.strip().split("\n")
        lines = [ln for ln in lines if "ACC_CV" not in ln and ln.strip()]

        for ln in lines:
            parts = ln.split()
            if len(parts) < 4:
                continue

            model = parts[0]
            acc_m, acc_s = parts[1].split("±")
            f1_m, f1_s = parts[2].split("±")
            mcc_m, mcc_s = parts[3].split("±")

            rows.append({
                "vir_num": int(vir_num),
                "model": model,
                "ACC_mean": float(acc_m),
                "ACC_std": float(acc_s),
                "F1_mean": float(f1_m),
                "F1_std": float(f1_s),
                "MCC_mean": float(mcc_m),
                "MCC_std": float(mcc_s),
            })

    return pd.DataFrame(rows)


# ======================================================
#   绘图：mean ± std（限制误差线高度 + 顶部图例）
# ======================================================
def plot_metrics_comparison_simple(df, output_prefix="metrics_cv_0_vs_20k_same_style"):

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 16,
        "axes.labelsize": 19,
        "axes.titlesize": 20,
        "xtick.labelsize": 16,
        "ytick.labelsize": 16,
        "legend.fontsize": 15,
        "axes.linewidth": 1.5,
        "pdf.fonttype": 42,
        "figure.dpi": 300,
        "savefig.dpi": 600,
    })

    color_without = "#0C5DA5"
    color_with = "#FF6B35"
    edge_color = "#1A1A1A"

    # 取 vir_num = 0 和 20000
    df0 = df[df["vir_num"] == 0].sort_values("model")
    df20 = df[df["vir_num"] == 20000].sort_values("model")

    models = df0["model"].values
    metrics = ["ACC", "F1", "MCC"]
    metric_labels = ["Accuracy", "F1 Score", "MCC"]

    fig, axes = plt.subplots(1, 3, figsize=(20, 6.5))

    for idx, (metric, metric_label) in enumerate(zip(metrics, metric_labels)):
        ax = axes[idx]

        base_mean = df0[f"{metric}_mean"].values
        base_std  = df0[f"{metric}_std"].values
        aug_mean  = df20[f"{metric}_mean"].values
        aug_std   = df20[f"{metric}_std"].values

        x = np.arange(len(models))
        width = 0.38

        # -------- 先确定该指标的 y 轴范围（后面误差线要按这个裁剪） --------
        if metric == "MCC":
            ymin, ymax = 0.3, 1.05
        else:
            ymin, ymax = 0.6, 1.05

        # -------- 误差线：把 mean ± std 裁剪到 [ymin, ymax] 之内 --------
        # baseline
        base_lower = np.maximum(base_mean - base_std, ymin)
        base_upper = np.minimum(base_mean + base_std, ymax)
        base_err_down = base_mean - base_lower
        base_err_up   = base_upper - base_mean
        base_yerr = np.vstack([base_err_down, base_err_up])

        # augmented
        aug_lower = np.maximum(aug_mean - aug_std, ymin)
        aug_upper = np.minimum(aug_mean + aug_std, ymax)
        aug_err_down = aug_mean - aug_lower
        aug_err_up   = aug_upper - aug_mean
        aug_yerr = np.vstack([aug_err_down, aug_err_up])

        # ======= 柱状图 =======
        ax.bar(
            x - width/2, base_mean, width,
            label="Without AAE",
            color=color_without,
            edgecolor=edge_color,
            linewidth=1.8,
            alpha=0.95,
            zorder=3,
        )

        ax.bar(
            x + width/2, aug_mean, width,
            label="With AAE",
            color=color_with,
            edgecolor=edge_color,
            linewidth=1.8,
            alpha=0.95,
            zorder=3,
        )

        # ======= 误差线（已裁剪，不会超过坐标轴） =======
        ax.errorbar(
            x - width/2, base_mean, yerr=base_yerr,
            fmt="none", ecolor="black",
            elinewidth=2, capsize=5, capthick=2,
            zorder=4,
        )

        ax.errorbar(
            x + width/2, aug_mean, yerr=aug_yerr,
            fmt="none", ecolor="black",
            elinewidth=2, capsize=5, capthick=2,
            zorder=4,
        )

        # ======= 坐标轴/标签样式 =======
        ax.set_ylabel(metric_label, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=45, ha="right")

        ax.set_ylim(ymin, ymax)

        ax.yaxis.grid(
            True, linestyle="-", alpha=0.15,
            linewidth=0.8, color="#AAAAAA",
        )
        ax.set_axisbelow(True)

        for label in ax.get_xticklabels():
            label.set_fontweight("bold")
        for label in ax.get_yticklabels():
            label.set_fontweight("bold")

        for spine in ax.spines.values():
            spine.set_linewidth(1.5)
            spine.set_color("#2B2B2B")

        leg = ax.legend(
            loc="upper right",
            frameon=True,
            framealpha=0.95,
            edgecolor="#2B2B2B",
            fontsize=11,
            fancybox=False,
            shadow=False,
        )
        for text in leg.get_texts():
            text.set_fontweight("bold")
            text.set_color("black")

    plt.savefig(f"{output_prefix}.png", dpi=600, bbox_inches="tight")
    plt.savefig(f"{output_prefix}.pdf", dpi=600, bbox_inches="tight")
    plt.show()

    print("图已保存：", f"{output_prefix}.png / .pdf")


# ======================================================
#  主程序
# ======================================================
if __name__ == "__main__":
    log_path = "experiment_log.txt"

    df = parse_cv_from_log(log_path)

    df2 = df[df["vir_num"].isin([0, 20000])]
    print(df2)

    plot_metrics_comparison_simple(df2)
