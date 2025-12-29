
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve, auc, average_precision_score
from scipy.interpolate import PchipInterpolator
import sys


def load_probabilities(pkl_file):
    """加载预测概率文件"""
    with open(pkl_file, 'rb') as f:
        data = pickle.load(f)
    return data


def smooth_curve_natural(x, y, n_points=300):
    """
    自然平滑曲线（保持单调性）
    
    使用PCHIP插值：
    - 保证曲线单调性
    - 无过冲（不会超出原始数据范围）
    - 更自然的曲线形状
    """
    if len(x) >= 100:  # 样本足够多，不需要插值
        return x, y
    
    # 确保x单调递增
    sort_idx = np.argsort(x)
    x_sorted = x[sort_idx]
    y_sorted = y[sort_idx]
    
    # 去除重复的x值（取平均y）
    x_unique = []
    y_unique = []
    for i in range(len(x_sorted)):
        if i == 0 or x_sorted[i] != x_sorted[i-1]:
            x_unique.append(x_sorted[i])
            # 收集所有相同x的y值
            mask = x_sorted == x_sorted[i]
            y_unique.append(y_sorted[mask].mean())
    
    x_unique = np.array(x_unique)
    y_unique = np.array(y_unique)
    
    if len(x_unique) < 3:  # 点太少，不插值
        return x_unique, y_unique
    
    # 使用PCHIP插值（保单调）
    try:
        pchip = PchipInterpolator(x_unique, y_unique)
        x_interp = np.linspace(x_unique.min(), x_unique.max(), n_points)
        y_interp = pchip(x_interp)
        
        # 轻微clip（处理数值误差）
        y_interp = np.clip(
            y_interp,
            max(0, y_unique.min() - 0.01),
            min(1, y_unique.max() + 0.01)
        )
        
        return x_interp, y_interp
    except Exception:
        # 如果插值失败，返回原始数据
        return x_unique, y_unique


def plot_roc_pr_comparison(all_probabilities, output_prefix='roc_pr_comparison'):
    """
    绘制ROC和PR曲线对比（仅0 vs 20000，1×2布局）
    
    左图：ROC曲线（两个配置重叠对比）
    右图：PR曲线（两个配置重叠对比）
    """
    
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
        
        # 字体全面更大
        'font.size': 18,
        'axes.labelsize': 22,
        'axes.titlesize': 24,
        'xtick.labelsize': 20,
        'ytick.labelsize': 20,
        'legend.fontsize': 18,

        # 坐标轴线更粗
        'axes.linewidth': 3,

        # PDF优雅字体
        'pdf.fonttype': 42,
        'figure.dpi': 300,
        'savefig.dpi': 600
    })

    
    # ==================== 配色（区分baseline和20000）====================
    # Baseline: 浅色 + 虚线
    # 20000: 深色 + 实线
    colors_baseline = {
        'XGBoost': '#6BA3D6',       # 浅蓝
        'RF': '#FFB380',            # 浅橙
        'SVC': '#6BA3D6',
        'Logistic': '#C8A882',      # 浅棕
        'KNN': '#7FBF7F',           # 浅绿
        'DecisionTree': '#BFA3DC',  # 浅紫
        'GBE': '#F07B8E'            # 浅红
    }
    
    colors_20000 = {
        'XGBoost': '#0C5DA5',
        'RF': '#FF6B35',
        'SVC': '#00539B',
        'Logistic': '#8B4513',
        'KNN': '#2E8B57',
        'DecisionTree': '#9370DB',
        'GBE': '#DC143C'
    }
    
    # 筛选数据
    vir_nums = [0, 20000]
    
    # ==================== 创建1×2布局 ====================
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))
    
    # ==================== 左图：ROC曲线对比 ====================
    ax_roc = axes[0]
    
    # 虚线：随机猜测
    ax_roc.plot(
        [0, 1], [0, 1],
        'k--',
        linewidth=3,   # 稍微加粗
        label='_nolegend_',
        alpha=0.35,
        zorder=1
    )
    
    # 绘制两个配置的ROC曲线
    for vir_num in vir_nums:
        data = all_probabilities[vir_num]
        y_true = data['y_true']
        y_pred_proba = data['y_pred_proba']
        
        n_samples = len(y_true)
        print(f"  ROC - vir_num={vir_num}: {n_samples} samples")
        
        # 线型与样式
        if vir_num == 0:
            colors = colors_baseline
            linestyle = '--'
            linewidth = 4.0          # baseline 曲线更粗
            alpha = 0.75
            label_suffix = ' (without AAE)'
        else:
            colors = colors_20000
            linestyle = '-'
            linewidth = 4.6          # 20k 曲线最粗，主角
            alpha = 0.95
            label_suffix = ' (with AAE)'
        
        for model_name, y_proba in y_pred_proba.items():
            fpr, tpr, _ = roc_curve(y_true, y_proba)
            
            # 自然平滑处理
            fpr_smooth, tpr_smooth = smooth_curve_natural(fpr, tpr, n_points=300)
            roc_auc = auc(fpr, tpr)
            
            ax_roc.plot(
                fpr_smooth,
                tpr_smooth,
                linestyle=linestyle,
                linewidth=linewidth,
                label=f'{model_name}{label_suffix}',
                color=colors.get(model_name, '#666666'),
                alpha=alpha,
                zorder=3 if vir_num == 20000 else 2
            )
    
    ax_roc.set_xlabel('False positive rate', fontweight='bold', labelpad=10)
    ax_roc.set_ylabel('True positive rate', fontweight='bold', labelpad=10)
    # ax_roc.set_title(
    #     'a) ROC curves with and without AAE',
    #     fontweight='bold',
    #     loc='left',
    #     pad=15
    # )
    ax_roc.set_xlim([-0.02, 1.02])
    ax_roc.set_ylim([-0.02, 1.02])
    ax_roc.grid(True, linestyle='--', alpha=0.15, linewidth=1.2, color='#AAAAAA')
    ax_roc.legend(
        loc='lower right',
        frameon=True,
        bbox_to_anchor=(1.01, 0.00),   # ← 往右移动（1.00 → 1.05）
        framealpha=0.97,
        edgecolor='#2B2B2B',
        fontsize=11,
        ncol=2
    )
    for text in ax_roc.get_legend().get_texts():
        text.set_fontweight('bold')

    for label in ax_roc.get_xticklabels():
        label.set_fontweight('bold')
    for label in ax_roc.get_yticklabels():
        label.set_fontweight('bold')
    # 边框美化：去掉上/右边框
    ax_roc.spines['top'].set_visible(False)
    ax_roc.spines['right'].set_visible(False)
    for side in ['bottom', 'left']:
        ax_roc.spines[side].set_linewidth(2.5)
        ax_roc.spines[side].set_color('#2B2B2B')
    
    # ==================== 右图：PR曲线对比 ====================
    ax_pr = axes[1]
    
    for vir_num in vir_nums:
        data = all_probabilities[vir_num]
        y_true = data['y_true']
        y_pred_proba = data['y_pred_proba']
        
        n_samples = len(y_true)
        print(f"  PR  - vir_num={vir_num}: {n_samples} samples")
        
        # 线型与样式
        if vir_num == 0:
            colors = colors_baseline
            linestyle = '--'
            linewidth = 4.0
            alpha = 0.75
            label_suffix = ' (without AAE)'
        else:
            colors = colors_20000
            linestyle = '-'
            linewidth = 4.6
            alpha = 0.95
            label_suffix = ' (with AAE)'
        
        for model_name, y_proba in y_pred_proba.items():
            precision, recall, _ = precision_recall_curve(y_true, y_proba)
            
            # PR 曲线平滑
            recall_smooth, precision_smooth = smooth_curve_natural(
                recall,
                precision,
                n_points=300
            )
            ap = average_precision_score(y_true, y_proba)
            
            ax_pr.plot(
                recall_smooth,
                precision_smooth,
                linestyle=linestyle,
                linewidth=linewidth,
                label=f'{model_name}{label_suffix}',
                color=colors.get(model_name, '#666666'),
                alpha=alpha,
                zorder=3 if vir_num == 20000 else 2
            )
    
    ax_pr.set_xlabel('Recall', fontweight='bold', labelpad=10)
    ax_pr.set_ylabel('Precision', fontweight='bold', labelpad=10)
    # ax_pr.set_title(
    #     'b) PR curves with and without AAE',
    #     fontweight='bold',
    #     loc='left',
    #     pad=15
    # )
    ax_pr.set_xlim([-0.02, 1.02])
    ax_pr.set_ylim([-0.02, 1.02])
    ax_pr.grid(True, linestyle='--', alpha=0.15, linewidth=0.8, color='#AAAAAA')
    ax_pr.legend(
        loc='lower left',
        frameon=True,
        framealpha=0.97,
        edgecolor='#2B2B2B',
        fontsize=11,
        ncol=2
    )
    for text in ax_pr.get_legend().get_texts():
        text.set_fontweight('bold')
    for label in ax_pr.get_xticklabels():
        label.set_fontweight('bold')
    for label in ax_pr.get_yticklabels():
        label.set_fontweight('bold')

    # 边框美化：去掉上/右边框
    ax_pr.spines['top'].set_visible(False)
    ax_pr.spines['right'].set_visible(False)
    for side in ['bottom', 'left']:
        ax_pr.spines[side].set_linewidth(1.5)
        ax_pr.spines[side].set_color('#2B2B2B')
    
    # ==================== 布局和保存 ====================
    plt.tight_layout(pad=2.5, w_pad=2.5)
    
    plt.savefig(f'{output_prefix}.png', dpi=600, bbox_inches='tight', pad_inches=0.1)
    plt.savefig(f'{output_prefix}.pdf', format='pdf', bbox_inches='tight', pad_inches=0.1)
    
    print(f"\n✓ ROC/PR comparison saved:")
    print(f"  - {output_prefix}.png")
    print(f"  - {output_prefix}.pdf")
    
    plt.show()

 
# ==================== 主程序 ====================
if __name__ == "__main__":
    pkl_file = 'predictions_probabilities.pkl'

    print(f"加载预测概率: {pkl_file}")
    all_probabilities = load_probabilities(pkl_file)
    
    print("✓ 加载完成")
    print(f"样本数量配置: {sorted(all_probabilities.keys())}")
    
    # 检查是否有0和20000的数据
    if 0 not in all_probabilities or 20000 not in all_probabilities:
        print("⚠️  数据中缺少 vir_num=0 或 20000，请检查！")
        sys.exit(1)
    
    # 绘制ROC/PR曲线对比
    print("\n绘制ROC和PR曲线对比（0 vs 20000）...")
    plot_roc_pr_comparison(
        all_probabilities,
        output_prefix='roc_pr_comparison_0_vs_20k_improved'
    )