
import os
import re
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ==================== 1. 读取log文件 ====================

def parse_log_file(log_path):
    """
    解析 log 文件，提取每个 vir_num 下各模型的 5 折 CV 结果。

    日志格式（来自 ablation 脚本）类似：
      实验 1/5: vir_num = 0
      ...
      5 折交叉验证结果:
      model  ACC_CV      F1_CV      MCC_CV
      XGBoost  0.9000±0.0200  0.9100±0.0150  0.8000±0.0300
      ...

    本函数会返回一个 DataFrame，列包括：
      ['vir_num', 'model', 'ACC_mean', 'ACC_std', 'F1_mean', 'F1_std', 'MCC_mean', 'MCC_std']
    """
    with open(log_path, 'r', encoding='utf-8') as f:
        content = f.read()

    # 更通用的正则：
    #  - 实验 1/5: vir_num = 0
    #  - 中间若干行
    #  - 5 折交叉验证结果:
    #  - 接着是一段表格，以 "====" 或下一个 "实验 " 为结束
    pattern = r'实验\s+\d+/\d+:\s+vir_num\s*=\s*(\d+).*?5\s*折交叉验证结果:(.*?)(?=\n=+|\n实验\s+\d+/\d+:|$)'
    matches = re.findall(pattern, content, re.DOTALL)

    data = []
    for vir_num, table in matches:
        # 每个 table 是类似：
        # model  ACC_CV      F1_CV      MCC_CV
        # XGBoost  0.9000±0.0200  0.9100±0.0150  0.8000±0.0300
        lines = [l.strip() for l in table.split('\n') if l.strip()]
        if not lines:
            continue

        # 跳过包含表头的行
        for line in lines:
            if 'model' in line:
                continue
            parts = line.split()
            if len(parts) < 4:
                continue

            model = parts[0]
            acc_cv = parts[1]
            f1_cv = parts[2]
            mcc_cv = parts[3]

            # 形如 "0.9000±0.0200"
            try:
                acc_mean, acc_std = acc_cv.split('±')
                f1_mean, f1_std = f1_cv.split('±')
                mcc_mean, mcc_std = mcc_cv.split('±')
            except ValueError:
                # 格式不对就跳过这一行
                continue

            data.append({
                'vir_num': int(vir_num),
                'model': model,
                'ACC_mean': float(acc_mean),
                'ACC_std': float(acc_std),
                'F1_mean': float(f1_mean),
                'F1_std': float(f1_std),
                'MCC_mean': float(mcc_mean),
                'MCC_std': float(mcc_std),
            })

    return pd.DataFrame(data)


# ==================== 2. 绘图函数 ====================

def plot_cv_results(
    df_full: pd.DataFrame,
    vir_nums_to_show=(2000, 5000, 20000, 50000),
    output_file='figure_cv_comparison_2_5_20_50k.pdf',
    show_improvement=True,
):
    """
    只绘制 vir_num in vir_nums_to_show 的子图，但提升百分比仍相对 0k baseline。

    Args:
        df_full         : parse_log_file 得到的完整 DataFrame（含 0k）
        vir_nums_to_show: 要画出来的 vir_num 列表（默认 2k/5k/20k/50k）
        output_file     : pdf 输出文件名
        show_improvement: 是否显示相对 baseline 的平均提升百分比（F1）
    """

    # 仅取我们关心的增强配置
    df = df_full[df_full['vir_num'].isin(vir_nums_to_show)].copy()
    vir_nums = sorted(df['vir_num'].unique())
    if len(vir_nums) != 4:
        print(f"⚠️  期望 4 个 vir_num (2k/5k/20k/50k)，但实际找到: {vir_nums}")
    print(f"将绘制的 vir_num: {vir_nums}")

    # 模型列表（假设在不同 vir_num 下相同一批模型）
    models = df[df['vir_num'] == vir_nums[0]]['model'].values


    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
        'font.size': 18,               # 全局字体更大
        'axes.labelsize': 22,          # 坐标轴名称更大
        'axes.titlesize': 24,          # 标题更大
        'xtick.labelsize': 20,         # x 轴刻度更大
        'ytick.labelsize': 20,         # y 轴刻度更大

        'axes.linewidth': 2.2,         # 坐标轴线条更粗
        'xtick.major.width': 2.2,
        'ytick.major.width': 2.2,
        'xtick.major.size': 6,
        'ytick.major.size': 6,

        'xtick.direction': 'out',
        'ytick.direction': 'out',
        'pdf.fonttype': 42,
        'figure.dpi': 300,
        'savefig.dpi': 600,
    })


    # ==================== 配色 ====================
    colors = {
        'XGBoost': '#0C5DA5',
        'RF': '#FF6B35',
        'SVC': '#00539B',
        'Logistic': '#8B4513',
        'KNN': '#2E8B57',
        'DecisionTree': '#9370DB',
        'GBE': '#DC143C',
    }

    # ==================== baseline F1（vir_num=0） ====================
    baseline_f1 = {}
    if show_improvement and (0 in df_full['vir_num'].unique()):
        df_baseline = df_full[df_full['vir_num'] == 0]
        for model in models:
            val = df_baseline[df_baseline['model'] == model]['F1_mean'].values
            if len(val) > 0:
                baseline_f1[model] = val[0]

    # ==================== 创建 2×2 布局 ====================
    fig, axes = plt.subplots(2, 2, figsize=(20, 12))
    axes = axes.flatten()

    # ==================== 统一 Y 轴范围 （按 F1）====================
    all_means = df['F1_mean'].values
    all_stds = df['F1_std'].values
    global_min = all_means.min() - all_stds.max() * 0.35 - 0.01
    global_max = all_means.max() + all_stds.max() * 0.35 + 0.02

    y_min_unified = max(0.65, global_min)
    y_max_unified = min(1.05, global_max + 0.02)  # ↑ 顶上多留 0.02 的空间


    # vir_num -> 标题中的文本
    sample_map = {
        2000: '2,000',
        5000: '5,000',
        20000: '20,000',
        50000: '50,000',
    }

    for idx, vir in enumerate(vir_nums):
        ax = axes[idx]
        df_subset = df[df['vir_num'] == vir]

        x = np.arange(len(models))
        width = 0.68

        ERROR_SCALE = 0.35
        MAX_ERR = 0.020

        # ----- 柱 + 误差线 + 数值标签 -----
        for i, model in enumerate(models):
            row = df_subset[df_subset['model'] == model].iloc[0]
            mean_val = row['F1_mean']
            std_val = row['F1_std']

            # 误差线
            std_display = min(std_val * ERROR_SCALE, MAX_ERR)
    
            ax.bar(
                i,
                mean_val,
                width,
                color=colors.get(model, '#666666'),
                edgecolor='#000000',       # 黑色边框
                linewidth=2.2,             # 线条更粗
                alpha=0.87,
                zorder=3,
            )

            # 误差线加粗
            ax.errorbar(
                i,
                mean_val,
                yerr=std_display,
                fmt='none',
                ecolor='black',
                elinewidth=2.2,            # 粗误差线
                capsize=5,
                capthick=2.0,
                zorder=4,
            )

            # 图注（数值标签）加黑 + 字体更大
            ax.text(
                i,
                mean_val + std_display + 0.006,  # ↑ 往上再抬一点
                f'{mean_val:.4f}',
                ha='center',
                va='bottom',
                fontsize=18,
                fontweight='bold',
                color='black',
            )


        # ----- 标题（含平均提升） -----
        base_title = f'{chr(97 + idx)}) {sample_map.get(vir, str(vir))} samples'
        title_text = base_title

        if show_improvement and baseline_f1:
            improvements = []
            for model in models:
                if model not in baseline_f1:
                    continue
                baseline_val = baseline_f1[model]
                current_val = df_subset[df_subset['model'] == model]['F1_mean'].values[0]
                if baseline_val > 0:
                    improvements.append((current_val - baseline_val) / baseline_val * 100.0)

            if improvements:
                avg_improve = np.mean(improvements)
                title_text += f' (Avg. +{avg_improve:.1f}%)'

        # ax.set_title(title_text, fontweight='bold', loc='left', pad=15)

        # ----- 坐标轴 ----- 
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=45, ha='right', rotation_mode='anchor')

        ax.set_ylabel('F1 score', fontweight='bold', labelpad=10)
        ax.set_ylim(y_min_unified, y_max_unified)

        # Y 轴刻度到 1.0 为止
        if y_max_unified > 1.0:
            ax.set_yticks([0.7, 0.8, 0.9, 1.0])
        else:
            y_ticks = np.arange(
                np.ceil(y_min_unified * 10) / 10,
                min(1.0, np.floor(y_max_unified * 10) / 10) + 0.1,
                0.1,
            )
            ax.set_yticks(y_ticks)

        # 网格
        # 网格
        ax.yaxis.grid(True, linestyle='-', alpha=0.15, linewidth=0.8, color='#AAAAAA')
        ax.set_axisbelow(True)

        # 边框
        for spine in ax.spines.values():
            spine.set_linewidth(2.2)
            spine.set_color('#1C1C1C')

        # ===== 加粗刻度字体（x / y 都加黑） =====
        for label in ax.get_xticklabels():
            label.set_fontweight('bold')
        for label in ax.get_yticklabels():
            label.set_fontweight('bold')



    # 如果 vir_nums 不足 4 个，隐藏多余子图
    if len(vir_nums) < 4:
        for j in range(len(vir_nums), 4):
            axes[j].axis('off')

    # 布局 & 保存
    plt.tight_layout(rect=[0, 0, 1, 0.99], pad=2.0, w_pad=3.0, h_pad=1.5)


    os.makedirs(os.path.dirname(output_file) or '.', exist_ok=True)
    plt.savefig(output_file, format='pdf', bbox_inches='tight', pad_inches=0.08)
    png_file = output_file.replace('.pdf', '.png')
    plt.savefig(png_file, dpi=600, bbox_inches='tight', pad_inches=0.08)

    print("✓ 改进版图表已生成")
    print(f"  PDF: {output_file}")
    print(f"  PNG: {png_file}")

    plt.show()


# ==================== 3. 主程序 ====================

if __name__ == "__main__":
    # log 文件路径
    if len(sys.argv) > 1:
        log_path = sys.argv[1]
    else:
        log_path = 'experiment_log.txt'

    print(f"正在读取: {log_path}")
    df_full = parse_log_file(log_path)

    print("✓ 解析完成")
    print(f"  vir_num 列表（全部）: {sorted(df_full['vir_num'].unique())}")
    print(f"  模型数量: {len(df_full['model'].unique())}")
    print(f"  总记录数: {len(df_full)}")

    root_save = './show_result'
    os.makedirs(root_save, exist_ok=True)

    print("\n正在生成 2k / 5k / 20k / 50k 的 CV 图表...")
    plot_cv_results(
        df_full,
        vir_nums_to_show=(2000, 5000, 20000, 50000),
        output_file=os.path.join(root_save, 'figure_cv_2k_5k_20k_50k_improved.pdf'),
        show_improvement=True,
    )

