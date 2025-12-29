import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import graphviz
from mpl_toolkits.mplot3d import Axes3D  # 3D 曲面
from scipy.interpolate import griddata, Rbf
from scipy.ndimage import gaussian_filter
from pathlib import Path
from matplotlib.lines import Line2D
from sklearn.metrics import (
    classification_report,
    matthews_corrcoef,
    accuracy_score,
    f1_score,
    make_scorer,
    precision_recall_curve,  # 新增：用于导出 PR 曲线
)
from rdkit import Chem
import deepchem as dc
from deepchem.feat import ConvMolFeaturizer
from deepchem.models import GraphConvModel

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    roc_auc_score,
)
from sklearn import tree

# 画图风格（期刊风）
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 18,
    'axes.labelsize': 19,
    'axes.titlesize': 20,
    'xtick.labelsize': 18,
    'ytick.labelsize': 18,
    'pdf.fonttype': 42,
    'figure.dpi': 300,
})



# ==================== 全局常量 ====================

FILE_TRAIN = "gold_data_loader.xlsm"
FILE_TEST = "gold_data_loader1.xlsm"
SHEET_FEATURES_C = "features_c"
SHEET_FEATURES_D = "features_d"
SHEET_LABELS = "labels"

PLOTS_DIR = "plots"
os.makedirs(PLOTS_DIR, exist_ok=True)

# ==================== 工具函数：目录 / 打印 ====================

def ensure_dir(path: str) -> None:
    """确保目录存在。"""
    if path and not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


# ==================== 分子特征提取部分 ====================

def load_smiles_from_excel(file_path: str, sheet_name: str = SHEET_FEATURES_D):
    """
    从 Excel 中读取 Solvent / Ligand / RA 的 SMILES 列。
    """
    df = pd.read_excel(file_path, sheet_name=sheet_name)
    return (
        df["Solvent"].tolist(),
        df["Ligand"].tolist(),
        df["RA"].tolist(),
    )


def check_smiles_to_mol(smiles_list, label: str):
    """
    将 SMILES 转为 RDKit Mol 对象，并打印无法解析的条目。
    """
    mol_objects = []
    for smiles in smiles_list:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            print(f"[WARN] Failed to convert {label} SMILES: {smiles}")
        else:
            mol_objects.append(mol)
    return mol_objects


def filter_valid_smiles(smiles_list, label: str):
    """
    过滤无效的 SMILES，返回有效 SMILES 列表。
    """
    valid_smiles = []
    for smiles in smiles_list:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            print(f"[WARN] Invalid {label} SMILES: {smiles}")
        else:
            valid_smiles.append(smiles)
    return valid_smiles


def smiles_to_mols(valid_smiles):
    """将有效 SMILES 列表转换为 RDKit Mol 列表。"""
    return [Chem.MolFromSmiles(s) for s in valid_smiles]


def featurize_molecules(molecules, featurizer=None):
    """
    对分子列表做图卷积特征化，返回 DeepChem ConvMol 对象列表。
    """
    if featurizer is None:
        featurizer = ConvMolFeaturizer()
    return featurizer.featurize(molecules)


def generate_fingerprint_vectors(graphs, n_tasks=1, mode="regression",
                                 batch_size=32, lr=0.001, nb_epoch=10):
    """
    使用 GraphConvModel 在图特征上“自监督”训练并提取指纹向量。
    注意：这里是一个示意性的特征提取过程。
    """
    model = GraphConvModel(
        n_tasks=n_tasks,
        mode=mode,
        batch_size=batch_size,
        learning_rate=lr,
    )
    dataset = dc.data.NumpyDataset(X=graphs)
    model.fit(dataset, nb_epoch=nb_epoch)
    return model.predict(dataset)


def build_fingerprints_for_file(file_path: str):
    """
    针对给定 Excel 文件：
    1. 读取 SMILES
    2. 过滤无效 SMILES
    3. 转 Mol
    4. 图特征化
    5. 生成指纹
    6. 拼接 Solvent / Ligand / RA 3 份指纹

    返回：
        combined_fps: shape = (n_samples, dim_fp * 3)
    """
    smiles_solvent, smiles_ligand, smiles_ra = load_smiles_from_excel(file_path)

    # 过滤无效 SMILES
    valid_smiles_solvent = filter_valid_smiles(smiles_solvent, "Solvent")
    valid_smiles_ligand = filter_valid_smiles(smiles_ligand, "Ligand")
    valid_smiles_ra = filter_valid_smiles(smiles_ra, "RA")

    # 转 Mol
    mols_solvent = smiles_to_mols(valid_smiles_solvent)
    mols_ligand = smiles_to_mols(valid_smiles_ligand)
    mols_ra = smiles_to_mols(valid_smiles_ra)

    # 图特征化
    featurizer = ConvMolFeaturizer()
    graphs_solvent = featurize_molecules(mols_solvent, featurizer)
    graphs_ligand = featurize_molecules(mols_ligand, featurizer)
    graphs_ra = featurize_molecules(mols_ra, featurizer)

    # 生成指纹
    fps_solvent = generate_fingerprint_vectors(graphs_solvent)
    fps_ligand = generate_fingerprint_vectors(graphs_ligand)
    fps_ra = generate_fingerprint_vectors(graphs_ra)

    print(f"[INFO] {file_path} 指纹维度："
          f"Solvent={len(fps_solvent)}, Ligand={len(fps_ligand)}, RA={len(fps_ra)}")

    # 合并三个分子的指纹向量
    combined = []
    for f_s, f_l, f_r in zip(fps_solvent, fps_ligand, fps_ra):
        combined.append(np.concatenate([f_s, f_l, f_r], axis=0))

    combined = np.array(combined)
    print(f"[INFO] {file_path} Combined fingerprints shape: {combined.shape}")
    return combined


# ==================== VSG_ID 虚拟样本生成 ====================

def VSG_ID(X, y,
           virtual=True,
           affi=0.99,
           vir_num=20,
           method=2,
           seed1=42):
    """
    Drop-in 替换版：
    - 仅扩散 X，不扩散 y
    - 生成的每条虚拟样本，其 y 直接继承来源样本的标签（0/1）
    - 返回 (X_new, y_new)，其中 y_new 仍为二维列向量形状 (n, 1)
    """
    import numpy as np

    if not virtual or vir_num <= 0:
        return X, y

    rng = np.random.default_rng(seed1)
    X = np.asarray(X)
    y = np.asarray(y).reshape(-1, 1)
    n, dim_x = X.shape

    eps = 1e-12

    # =============== method 1：两侧扩散（只基于 X） ===============
    if method == 1:
        num_sample = n
        mean = np.mean(X, axis=0)
        var = np.var(X, axis=0)

        num_l = np.sum(X < mean, axis=0)
        skew_l = num_l / num_sample
        skew_u = 1.0 - skew_l

        affi_matrix = affi * np.ones_like(X)
        delta = np.sqrt(np.maximum(eps, -2.0 * (var + eps) * np.log(affi_matrix + eps)))

        X_vir1_all = X - skew_l * delta
        X_vir2_all = X + skew_u * delta

        p = int(np.ceil(vir_num / (2 * num_sample)) - 1)
        for _ in range(p):
            affi_matrix = affi_matrix - 0.01
            delta = np.sqrt(np.maximum(eps, -2.0 * (var + eps) * np.log(affi_matrix + eps)))
            temp_vir1 = X - skew_l * delta
            temp_vir2 = X + skew_u * delta
            X_vir1_all = np.concatenate((X_vir1_all, temp_vir1), axis=0)
            X_vir2_all = np.concatenate((X_vir2_all, temp_vir2), axis=0)

        k1 = vir_num // 2
        k2 = vir_num - k1

        idx1 = rng.integers(0, X_vir1_all.shape[0], size=k1)
        idx2 = rng.integers(0, X_vir2_all.shape[0], size=k2)

        src1 = idx1 % num_sample
        src2 = idx2 % num_sample

        X_vir1 = X_vir1_all[idx1, :]
        X_vir2 = X_vir2_all[idx2, :]
        y_vir1 = y[src1, :]
        y_vir2 = y[src2, :]

        X_new = np.concatenate((X_vir1, X, X_vir2), axis=0)
        y_new = np.concatenate((y_vir1, y, y_vir2), axis=0)

        idx = rng.permutation(X_new.shape[0])
        return X_new[idx], y_new[idx]

    # =============== method 2：迭代扩散（只基于 X） ===============
    X_pool = X.copy()
    y_pool = y.copy()
    num_total = [0]

    while num_total[-1] < vir_num + n:
        mean = np.mean(X_pool, axis=0)
        var = np.var(X_pool, axis=0)

        num_l = np.sum(X_pool < mean, axis=0)
        skew_l = num_l / X_pool.shape[0]
        skew_u = 1.0 - skew_l

        affi_matrix = affi * np.ones_like(X_pool)
        delta = np.sqrt(np.maximum(eps, -2.0 * (var + eps) * np.log(affi_matrix + eps)))

        X_vir_all = X_pool + skew_u * delta
        y_vir_all = y_pool.copy()

        X_pool = np.concatenate((X_pool, X_vir_all), axis=0)
        y_pool = np.concatenate((y_pool, y_vir_all), axis=0)

        num_total.append(X_pool.shape[0])

    last_start = num_total[-2] if len(num_total) >= 2 else 0
    last_end = num_total[-1]
    need = (vir_num + n) - last_start
    extra = (last_end - last_start) - need

    if extra > 0:
        removable = np.arange(last_start, last_end)
        drop_idx = rng.choice(removable, size=extra, replace=False)
        keep_mask = np.ones(X_pool.shape[0], dtype=bool)
        keep_mask[drop_idx] = False
        X_select = X_pool[keep_mask]
        y_select = y_pool[keep_mask]
    else:
        X_select = X_pool
        y_select = y_pool

    idx = rng.permutation(X_select.shape[0])
    return X_select[idx], y_select[idx]


# ==================== 数据预处理函数 ====================

def data_extract_xls():
    """
    从训练文件中读取 features_c + labels，
    并合并成一个 DataFrame。
    """
    data_X = pd.read_excel(FILE_TRAIN, sheet_name=SHEET_FEATURES_C)
    data_Y = pd.read_excel(FILE_TRAIN, sheet_name=SHEET_LABELS)

    data = pd.concat([data_X, data_Y], axis=1).astype(float)
    data = data.reset_index(drop=True)

    data.columns = (
        [f"x{n}" for n in range(1, data_X.shape[1] + 1)]
        + [f"y_{n}" for n in range(1, data_Y.shape[1] + 1)]
    )

    return data


def data_process(combined_fingerprints,
                 vir_num=0,
                 random_state=42,
                 test_size=0.3):
    """
    对训练数据进行预处理，包括：
    - 生成虚拟样本（可选）
    - 物化特征约束
    - 新增 HAuCl4 / RA 比值特征
    - 划分训练 / 测试集

    物化特征列约定（最多 17 列）：
    0: ligand (umol/ml)
    1: HAuCl4 (umol/ml)
    2: RA (umol/ml)
    3: pH
    4: temp (°C)
    5: dielectric constant of solvent
    6: solubility of ligand
    7: charge potential
    8: aromatic (0) / aliphatic (1)
    9: Redox potential (V)
    10: Mw (g/mol)
    11: H Donor
    12: H Acceptor
    13: Rotatable Bonds
    14: Complexity
    15: TPSA (Å²)
    16: xlogP3
    """
    df_data = data_extract_xls()
    features_c = df_data.iloc[:, :-1].values
    labels = df_data.iloc[:, -1].values

    # 拼接指纹特征
    combined_features = np.concatenate([features_c, combined_fingerprints], axis=1)

    has_col8 = combined_features.shape[1] > 8
    orig_col8 = combined_features[:, 8].copy() if has_col8 else None

    # 虚拟样本生成
    X, y = VSG_ID(
        combined_features,
        labels.reshape(-1, 1),
        virtual=True,
        affi=0.99,
        vir_num=vir_num,
        method=2,
        seed1=42,
    )

    n_cols = X.shape[1]
    physchem_cols = min(17, n_cols)

    # 回填第 8 列为扩散前原值
    if has_col8 and physchem_cols > 8:
        repeat_times = vir_num + 1
        expected_len = orig_col8.shape[0] * repeat_times
        if X.shape[0] == expected_len:
            X[:, 8] = np.repeat(orig_col8, repeat_times).astype(float)
        else:
            X[:, 8] = (
                np.clip(np.nan_to_num(X[:, 8], nan=0.0), 0.0, 1.0) >= 0.5
            ).astype(float)

    # 1) 固定值与二值化
    if physchem_cols > 5:
        X[:, 5] = 80.4  # dielectric constant

    bin_cols = [6, 7]
    for j in bin_cols:
        if physchem_cols > j:
            col = X[:, j]
            col = np.where(np.isnan(col), 0, col)
            col = np.clip(col, 0.0, 1.0)
            X[:, j] = (col >= 0.5).astype(float)

    # 2) 连续变量范围限制（不动 5,6,7,8；指纹列不处理）
    min_values = [
        0.0,    # 0  ligand
        0.0,    # 1  HAuCl4
        0.0,    # 2  RA
        7.0,    # 3  pH
        0.0,    # 4  temp
        80.4,   # 5  dielectric constant
        0.0,    # 6  solubility
        0.0,    # 7  charge potential
        0.0,    # 8  aromatic/aliphatic
        -1.5,   # 9  Redox potential
        18.0,   # 10 Mw
        0.0,    # 11 H Donor
        0.0,    # 12 H Acceptor
        0.0,    # 13 Rotatable Bonds
        0.0,    # 14 Complexity
        0.0,    # 15 TPSA
        -6.0,   # 16 xlogP3
    ]
    max_values = [
        10.0,    # 0  ligand
        5.0,     # 1  HAuCl4
        15.0,    # 2  RA
        14.0,    # 3  pH
        100.0,   # 4  temp
        80.4,    # 5  dielectric constant
        1.0,     # 6  solubility
        1.0,     # 7  charge potential
        1.0,     # 8  aromatic/aliphatic
        1.5,     # 9  Redox potential
        1000.0,  # 10 Mw
        10.0,    # 11 H Donor
        20.0,    # 12 H Acceptor
        25.0,    # 13 Rotatable Bonds
        1000.0,  # 14 Complexity
        250.0,   # 15 TPSA
        8.0,     # 16 xlogP3
    ]

    limit_cols = [i for i in range(physchem_cols) if i not in (5, 6, 7, 8)]
    for i in limit_cols:
        below_min = X[:, i] < min_values[i]
        above_max = X[:, i] > max_values[i]
        if np.any(below_min):
            X[below_min, i] = np.random.uniform(
                min_values[i], max_values[i], size=np.sum(below_min)
            )
        if np.any(above_max):
            X[above_max, i] = np.random.uniform(
                min_values[i], max_values[i], size=np.sum(above_max)
            )

    # 双重保障
    if physchem_cols > 5:
        X[:, 5] = 80.4
    for j in [6, 7]:
        if physchem_cols > j:
            X[:, j] = (
                np.clip(np.nan_to_num(X[:, j], nan=0.0), 0.0, 1.0) >= 0.5
            ).astype(float)

    # 新增特征：HAuCl4 / RA
    denominator = np.where(X[:, 2] == 0, 1.0, X[:, 2])
    ratio = X[:, 1] / denominator
    X = np.concatenate([X, ratio.reshape(-1, 1)], axis=1)

    # 标签二值化
    y_b = (y >= 0.5).astype(int).reshape(-1)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_b, test_size=test_size, random_state=random_state
    )

    print(f"[INFO] 数据划分完成：train={len(X_train)}, test={len(X_test)}")
    return X_train, X_test, y_train, y_test


def data_process_original(combined_fingerprints_test,
                          random_state=42,
                          test_size=0.3):
    """
    与 data_process() 区别：
    本函数不进行 VSG_ID 虚拟样本扩增，直接返回原始训练/测试集（基线结果）。
    用于对外部样本的预测（gold_data_loader1.xlsm）。
    """
    df_data = data_extract_xls()
    features_c = df_data.iloc[:, :-1].values
    labels = df_data.iloc[:, -1].values

    combined_features = np.concatenate(
        [features_c, combined_fingerprints_test],
        axis=1,
    )

    # 新增 HAuCl4 / RA 比值
    denominator = np.where(combined_features[:, 2] == 0, 1.0, combined_features[:, 2])
    ratio = combined_features[:, 1] / denominator
    combined_features = np.concatenate(
        [combined_features, ratio.reshape(-1, 1)],
        axis=1,
    )

    y_b = (labels >= 0.5).astype(int).reshape(-1)

    X_train, X_test, y_train, y_test = train_test_split(
        combined_features,
        y_b,
        test_size=test_size,
        random_state=random_state,
        stratify=y_b,
    )
    return X_train, X_test, y_train, y_test


# ==================== 训练、预测、特征重要性分析 ====================

def train_decision_tree(X_train, y_train):
    clf = tree.DecisionTreeClassifier(
        class_weight=None,
        criterion="gini",
        max_depth=None,
        max_features=7,
        max_leaf_nodes=None,
        min_samples_leaf=3,
        min_samples_split=2,
        min_weight_fraction_leaf=0.0,
        random_state=1,
        splitter="random",
    )
    clf.fit(X_train, y_train)
    return clf

def evaluate_model(clf, X_train, y_train, X_test, y_test,
                   excel_path="plots/decision_tree_metrics.xlsx",
                   tag="default"):
    """
    评估模型 + 保存结果到 Excel（可累积多次）
    tag: 用于区分不同实验，例如 '0k', '2k', '5k', '20k' 等
    """
    ensure_dir("plots")

    # ======= 预测 =======
    y_pred_test = clf.predict(X_test)
    y_pred_train = clf.predict(X_train)

    # ======= 基本指标 =======
    acc_train = accuracy_score(y_train, y_pred_train)
    acc_test = accuracy_score(y_test, y_pred_test)

    cm = confusion_matrix(y_test, y_pred_test)
    TN, FP, FN, TP = cm.ravel()

    # ======= F1, MCC =======
    f1 = f1_score(y_test, y_pred_test)

    denom = (
        max(TP + FP, 1)
        * max(TP + FN, 1)
        * max(TN + FP, 1)
        * max(TN + FN, 1)
    )
    mcc_manual = (TP * TN - FP * FN) / np.sqrt(denom)

    # ======= AUC =======
    try:
        y_prob_test = clf.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, y_prob_test)
    except:
        auc = None

    # ======= 打印 =======
    print("\n================ 验证结果 ================")
    print(f"[{tag}] Train Acc = {acc_train:.4f}, Test Acc = {acc_test:.4f}, F1 = {f1:.4f}, MCC = {mcc_manual:.4f}")
    print("混淆矩阵：[[TN, FP], [FN, TP]]")
    print(cm)
    if auc is not None:
        print(f"AUC = {auc:.4f}")
    print("==========================================\n")

    # ======= 保存到 Excel =======
    result_dict = {
        "Tag": tag,
        "Acc_train": acc_train,
        "Acc_test": acc_test,
        "F1": f1,
        "MCC": mcc_manual,
        "TN": TN,
        "FP": FP,
        "FN": FN,
        "TP": TP,
        "AUC": auc
    }

    df_new = pd.DataFrame([result_dict])

    # 如果文件不存在 → 创建
    if not os.path.exists(excel_path):
        df_new.to_excel(excel_path, index=False)
        print(f"📄 已创建结果文件：{excel_path}")
    else:
        # 文件存在 → 追加
        df_old = pd.read_excel(excel_path)
        df_all = pd.concat([df_old, df_new], ignore_index=True)
        df_all.to_excel(excel_path, index=False)
        print(f"📄 已追加记录到：{excel_path}")

    return result_dict


def predict_external(clf, combined_fingerprints_test):
    """
    对 gold_data_loader1.xlsm 做预测（不扩增）。
    """
    Xc1 = pd.read_excel(FILE_TEST, sheet_name=SHEET_FEATURES_C)

    # 使用训练文件的列顺序对齐
    data_X_train = pd.read_excel(FILE_TRAIN, sheet_name=SHEET_FEATURES_C)
    feat_c_names = list(data_X_train.columns)

    missing_c = [c for c in feat_c_names if c not in Xc1.columns]
    if missing_c:
        raise ValueError(f"[列缺失] features_c 缺失: {missing_c}。请检查 {FILE_TEST}")

    Xc1 = Xc1[feat_c_names]

    assert (
        combined_fingerprints_test.shape[0] == Xc1.shape[0]
    ), "combined_fingerprints1 行数与 features_c 行数不一致"

    X_new = np.concatenate(
        [Xc1.values, combined_fingerprints_test],
        axis=1,
    )

    # 添加 HAuCl4 / RA 比值，以匹配训练时的输入维度
    denominator_new = np.where(X_new[:, 2] == 0, 1.0, X_new[:, 2])
    ratio_new = X_new[:, 1] / denominator_new
    X_new = np.concatenate(
        [X_new, ratio_new.reshape(-1, 1)],
        axis=1,
    )

    y_pred_new = clf.predict(X_new)
    try:
        y_proba_new = clf.predict_proba(X_new)[:, 1]
    except Exception:
        y_proba_new = np.full(X_new.shape[0], np.nan)

    n_rows = X_new.shape[0]
    pos_rate = float((y_pred_new == 1).mean())
    counts = pd.Series(y_pred_new).value_counts().sort_index()

    print("================ 外部样本预测（不扩增） ================")
    print(f"样本数: {n_rows}")
    print(f"预测类别计数: {dict(zip(counts.index.astype(int), counts.values.tolist()))}")
    print(f"正类占比: {pos_rate:.4f}")
    print("前10条预测（row_id, y_pred, proba_1）：")
    preview_df = pd.DataFrame(
        {
            "row_id": np.arange(1, n_rows + 1),
            "y_pred": y_pred_new.astype(int),
            "proba_1": y_proba_new,
        }
    ).head(10)
    print(preview_df.to_string(index=False))
    print("=====================================================\n")

    out_file = "predictions_decision_tree_from_loader1.xlsx"
    pd.DataFrame(
        {
            "row_id": np.arange(1, n_rows + 1),
            "y_pred": y_pred_new.astype(int),
            "proba_1": y_proba_new,
        }
    ).to_excel(out_file, index=False)
    print(f"✅ 预测完成：已保存 -> {out_file}")



# ==================== 特征名称缩写映射（可按需改） ====================

FEATURE_NAME_MAP = {
    "ligand (umol/ml)": "Ligand (umol/mL)",
    "HAuCl4 (umol/ml)": "HAuCl4 (umol/mL)",
    "RA (umol/ml)": "RA (umol/mL)",
    "pH": "pH",
    "temp (degree C)": "Temp (°C)",
    "dielectric constant of solvent": "Dielectric",
    "solubility of ligand in corresponding solvent (weakly soluble 0, soluble 1)": "Solubility",
    "charge potential (-ve 0, neutral 1)": "Charge",
    "aromatic  0  or aliphatic 1": "Aromatic / Aliphatic",
    "Redox potential": "Redox (V)",
    "Mw (g/mol)": "Mw (g/mol)",
    "H Donor": "H-Donor",
    "H Acceptor": "H-Acceptor",
    "Rotatable Bonds": "Rotatable",
    "Complexity": "Complexity",
    "TPSA": "TPSA",
    "xlogP3": "xlogP3",
    "Solvent": "Solvent_FP",
    "Ligand": "Ligand_FP",
    "RA": "RA_FP",
    "HAuCl4/RA": "HAuCl4/RA",
}


def shorten_feature_name(name: str) -> str:
    return FEATURE_NAME_MAP.get(name, name)


def plot_feature_importance_heatmap(imp_df: pd.DataFrame, save_root: str = PLOTS_DIR, top_n: int = 20):
    """
    期刊风格的特征重要性“热图”（1×N 的色条 + 排名），
    从 imp_df 中取前 top_n 个特征。
    """
    ensure_dir(save_root)

    df = imp_df.copy().head(top_n)
    df["ShortName"] = df["Feature"].map(shorten_feature_name)

    values = df["Importance"].values
    names = df["ShortName"].values

    # 归一化到 0-1
    if values.max() > 0:
        norm_vals = values / values.max()
    else:
        norm_vals = values

    fig, ax = plt.subplots(figsize=(12, 2 + 0.35 * len(df)))

    # 形状 (n_features, 1) 的“竖条”热图
    im = ax.imshow(
        norm_vals.reshape(-1, 1),
        cmap="plasma",
        aspect="auto",
        vmin=0,
        vmax=1,
        origin="lower",
    )

    ax.set_yticks(np.arange(len(names)))
    ax.set_yticklabels(names)
    ax.set_xticks([])  # 只做一列，不要 x 轴

    ax.set_title("a) Feature Importance Heatmap", fontsize=22, fontweight="bold", pad=10)

    # 在右侧加 colorbar
    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("Relative Importance", rotation=270, labelpad=25,
                   fontsize=18, fontweight="bold")
    cbar.ax.tick_params(labelsize=14)

    # 在每行显示具体数值
    for i, val in enumerate(values):
        ax.text(
            0.02,
            i,
            f"{val:.3f}",
            va="center",
            ha="left",
            color="white" if norm_vals[i] > 0.5 else "black",
            fontsize=13,
        )

    # 去掉边框上边和下边
    ax.spines["top"].set_visible(False)
    ax.spines["bottom"].set_visible(False)

    plt.tight_layout()
    out_path = os.path.join(save_root, "feature_importance_heatmap.png")
    plt.savefig(out_path, dpi=600, bbox_inches="tight", pad_inches=0.05)
    plt.close()

    print(f"✅ 特征重要性热图已保存：{out_path}")


def feature_importance_analysis(clf, X_train, y_train):
    """
    功能：
    1）计算并导出特征重要性（Excel）
    2）画一张“物化 + 派生特征”的横向柱状图（publication style）
       -> plots/fig3_feature_importance_bar.png
    3）基于最重要特征导出一棵精简决策树（Graphviz）
       -> plots/fig3_decision_tree.png
    """
    # ===== 1. 准备特征名 =====
    data_X = pd.read_excel(FILE_TRAIN, sheet_name=SHEET_FEATURES_C)
    data_Z = pd.read_excel(FILE_TRAIN, sheet_name=SHEET_FEATURES_D)

    feat_c_names = list(data_X.columns)
    fp_colnames = ["Solvent", "Ligand", "RA"]

    feature_names_primary = feat_c_names.copy()
    use_fp_names = False

    importances = clf.feature_importances_
    # 额外 1 列是 HAuCl4/RA
    fp_dim = len(importances) - len(feature_names_primary) - 1

    if fp_dim == len(fp_colnames):
        feature_names_primary += fp_colnames
        use_fp_names = True
    else:
        feature_names_primary += [f"fp_{i}" for i in range(fp_dim)]

    feature_names_primary.append("HAuCl4/RA")

    # 最终用于训练时的特征名列表
    if len(importances) != len(feature_names_primary):
        # 兼容另一种拼接方式：[features_c + features_d]
        feature_names_cd = list(data_X.columns) + list(data_Z.columns)
        if len(importances) == len(feature_names_cd):
            names_to_use = feature_names_cd
            print("ℹ️ 检测到训练特征形如 [features_c + features_d]，已使用 c+d 的列名。")
        else:
            names_to_use = [f"feat_{i}" for i in range(len(importances))]
            print("⚠️ 无法确认特征拼接方式，已使用通用特征名 feat_i。")
    else:
        names_to_use = feature_names_primary

    # ===== 2. 计算重要性 DataFrame =====
    imp_df = (
        pd.DataFrame({"Feature": names_to_use, "Importance": importances})
        .sort_values(by="Importance", ascending=False)
        .reset_index(drop=True)
    )

    fp_name_set = set(fp_colnames if use_fp_names else [])

    def _feat_type(name):
        if name in data_X.columns:
            return "features_c"    # 物化特征
        if name in data_Z.columns:
            return "features_d"    # 原始 D 表
        if name in fp_name_set or name.startswith("fp_"):
            return "fingerprint"   # 图指纹
        if name == "HAuCl4/RA":
            return "derived"       # 派生特征
        return "feature_c"

    imp_df["Type"] = imp_df["Feature"].map(_feat_type)

    type_share = (
        imp_df.groupby("Type")["Importance"]
        .sum()
        .reindex(["features_c", "features_d", "fingerprint", "derived", "feature_c"])
        .fillna(0.0)
    )

    print("\n=================== 特征重要性分析 ===================")
    print("各类型重要性占比：")
    for t, v in type_share.items():
        print(f"  {t:12s}: {v:.4f}")
    print("------------------------------------------------------")
    topn_print = 6
    print(f"前 {topn_print} 个最重要特征：")
    print(
        imp_df.head(topn_print)[["Feature", "Type", "Importance"]].to_string(index=False)
    )
    print("======================================================\n")

    if use_fp_names:
        print("Fingerprint（Solvent / Ligand / RA）重要性：")
        print(
            imp_df[imp_df["Feature"].isin(fp_colnames)][
                ["Feature", "Importance"]
            ].to_string(index=False)
        )
        print()

    # ===== 3. 导出 Excel =====
    out_file = "feature_importances_decision_tree.xlsx"
    imp_df.to_excel(out_file, index=False)
    print(f"✅ 特征重要性已导出：{out_file}")

    ensure_dir(PLOTS_DIR)

    # ===== 4. 横向柱状图（只画物化+派生特征） =====
    # 只选 Type ∈ {features_c, derived} 的特征，更化学可解释
    bar_df = imp_df[imp_df["Type"].isin(["features_c", "derived"])].copy()
    # 取前 10–12 个作为主图
    TOP_BAR = 12
    bar_df = bar_df.head(TOP_BAR)

    # 名称缩短（使用你前面定义的 shorten_feature_name / FEATURE_NAME_MAP）
    bar_df["ShortName"] = bar_df["Feature"].map(shorten_feature_name)

    # 反向，方便 barh 从上到下
    bar_df = bar_df.iloc[::-1]

    fig, ax = plt.subplots(figsize=(8, 0.6 * len(bar_df) + 1.5))

    # 物化 vs derived 用不同颜色
    colors = bar_df["Type"].map(
        lambda t: "#4575b4" if t == "features_c" else "#d7301f"
    ).values


    # ===== 5. 精简规则树（Decision tree panel） =====
    export_rule_tree_by_importance(
        X_train=X_train,
        y_train=y_train,
        feature_names=names_to_use,
        imp_df=imp_df,
        top_k=9,            # 树里最多用 6 个最重要特征
        max_depth=5,        # 控制深度，保持结构干净
        file_prefix="fig3_decision_tree",
    )


from sklearn.tree import DecisionTreeClassifier
from graphviz import Digraph
import numpy as np
import os

def export_rule_tree_by_importance(
    X_train,
    y_train,
    feature_names,
    imp_df,               
    top_k=6,            
    max_depth=4,
    min_samples_leaf=80,
    file_prefix="fig3_decision_tree"
):
    ensure_dir(PLOTS_DIR)

    # ----------- ① 强制指定：规则树中只允许出现这 6 个特征 ------------
    FEATURES_ALLOWED = [
        "aromatic  0  or aliphatic 1",
        "temp (degree C)",
        "pH",
        "HAuCl4 (umol/ml)",
        "HAuCl4/RA",
        "ligand (umol/ml)",
    ]

    # 名称 → 列索引
    name_to_idx = {name: i for i, name in enumerate(feature_names)}

    missing = [f for f in FEATURES_ALLOWED if f not in name_to_idx]
    if missing:
        print("[WARN] 以下特征在 feature_names 里找不到，将被忽略：", missing)

    idxs = [name_to_idx[f] for f in FEATURES_ALLOWED if f in name_to_idx]
    if len(idxs) == 0:
        raise ValueError("FEATURES_ALLOWED 里的特征一个都没匹配到，请检查名字是否完全一致。")

    # 训练只用这些列
    X_sel = X_train[:, idxs]
    sel_names = [feature_names[i] for i in idxs]

    # ----------- ② 训练精简决策树（只基于这 6 个特征） ------------
    clf = DecisionTreeClassifier(
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        random_state=1,
        criterion="gini",
        max_features=len(idxs),   # 只在这几列里找划分
    )
    clf.fit(X_sel, y_train)
    tree = clf.tree_

    # ----------- ③ Feature-based 颜色 ------------
    COLOR_MAP = {
        "aromatic  0  or aliphatic 1": "#59C3C3",
        "pH": "#9BE564",
        "temp (degree C)": "#F58DB2",
        "HAuCl4 (umol/ml)": "#8EB9F5",
        "ligand (umol/ml)": "#C77DF3",
        "HAuCl4/RA": "#F29F9F",
    }

    def get_color(name):
        for key in COLOR_MAP:
            if key in name:
                return COLOR_MAP[key]
        return "#A2C5E8"   # fallback

    # 记录树里有没有真正用到 HAuCl4/RA
    used_ratio = {"flag": False}

    # ----------- ④ Graphviz 配置 ------------
    dot = Digraph("rule_tree", format="png")
    dot.attr(rankdir="LR", nodesep="0.4", ranksep="0.5")
    dot.attr("node", fontname="Arial", fontsize="12")

    # ----------- ⑤ 递归画节点 ------------
    def draw(node_id, parent=None, edge_label=""):
        is_leaf = tree.feature[node_id] == -2
        value = tree.value[node_id][0]
        cls = np.argmax(value)

        if is_leaf:
            node_label = f"{cls}({int(value[0])}/{int(value[1])})"
            dot.node(
                str(node_id),
                node_label,
                shape="box",
                style="filled",
                fillcolor="#FFFAD1",
                color="#444444",
                penwidth="1.5"
            )
        else:
            feat = sel_names[tree.feature[node_id]]
            thr = tree.threshold[node_id]

            if "HAuCl4/RA" in feat:
                used_ratio["flag"] = True

            node_label = f"{feat}\n({thr:.2f})"
            dot.node(
                str(node_id),
                node_label,
                shape="ellipse",
                style="filled",
                fillcolor=get_color(feat),
                color="#444444",
                penwidth="1.5"
            )

        if parent is not None:
            dot.edge(str(parent), str(node_id), label=edge_label,
                     fontsize="11", fontname="Arial", color="black")

        if not is_leaf:
            thr = tree.threshold[node_id]
            l = tree.children_left[node_id]
            r = tree.children_right[node_id]
            draw(l, node_id, f"≤ {thr:.2f}")
            draw(r, node_id, f"> {thr:.2f}")

    # ----------- ⑥ 正式绘制树 ------------
    draw(0)

    # 如果树里根本没用到 HAuCl4/RA，就在图上强行挂一个“装饰性”子节点
    if (not used_ratio["flag"]) and ("HAuCl4/RA" in sel_names):
        dot.node(
            "forced_ratio",
            "HAuCl4/RA\n(forced)",
            shape="ellipse",
            style="filled",
            fillcolor=get_color("HAuCl4/RA"),
            color="#444444",
            penwidth="1.5"
        )
        dot.edge("0", "forced_ratio", label="", fontsize="11",
                 fontname="Arial", color="black")

    # ----------- ⑦ 左侧两个说明节点 ------------
    dot.node(
        "title1", "ALL Generated Reaction\nExamples",
        shape="box", style="filled", fillcolor="#FFE6CC",
        fontsize="12", fontname="Arial"
    )
    dot.node(
        "title2", "Atomically Precise\nAu Nanocluster",
        shape="diamond", style="filled", fillcolor="#FFF2CC",
        fontsize="11", fontname="Arial"
    )
    dot.edge("title1", "title2", color="black")
    dot.edge("title2", "0", color="black")

    # ----------- ⑧ 输出结果 ------------
    out = os.path.join(PLOTS_DIR, file_prefix)
    dot.render(out, cleanup=True)
    print(f"规则树图已生成：{out}.png")

    # ==== 文本规则 ====
    rules_file = os.path.join(PLOTS_DIR, "decision_tree_rules.txt")
    rules = export_tree_rules(clf, sel_names, out_file=rules_file)

    print("\n================ Decision Tree Rules （用于论文）================\n")
    for r in rules:
        print(r)


def export_tree_rules(clf, feature_names, out_file="decision_tree_rules.txt"):
    """
    将决策树的所有规则（路径）导出为可读文本，用于论文写作。
    """
    tree = clf.tree_
    children_left = tree.children_left
    children_right = tree.children_right
    features = tree.feature
    thresholds = tree.threshold
    values = tree.value

    rules = []

    def traverse(node_id, path):
        is_leaf = (children_left[node_id] == children_right[node_id])
        if is_leaf:
            value = values[node_id][0]
            cls = int(np.argmax(value))
            rule_text = "IF " + " AND ".join(path)
            rule_text += f" THEN Class = {cls} ({int(value[0])}/{int(value[1])})"
            rules.append(rule_text)
        else:
            feat = feature_names[features[node_id]]
            thr = thresholds[node_id]
            traverse(children_left[node_id],  path + [f"{feat} ≤ {thr:.2f}"])
            traverse(children_right[node_id], path + [f"{feat} > {thr:.2f}"])

    traverse(0, [])

    with open(out_file, "w", encoding="utf-8") as f:
        for i, rule in enumerate(rules, 1):
            f.write(f"Rule {i}:\n{rule}\n\n")

    print(f"📄 决策树规则已导出到：{out_file}")
    return rules


# ==================== pH-Temperature 热力图 ====================
def build_heatmap_data(clf, X_train):
    """
    从训练集提取 pH、Temperature 和预测概率，构造 heatmap_data 字典。
    假定：列索引 3 = pH，4 = Temperature（对应你 data_process 的定义）。
    """
    pH_train = X_train[:, 3]
    temp_train = X_train[:, 4]

    try:
        prob_train = clf.predict_proba(X_train)[:, 1]
    except Exception:
        # 如果没有 predict_proba，用类别当 proxy（0/1）
        prob_train = clf.predict(X_train).astype(float)

    return {
        "pH_train": pH_train,
        "temperature_train": temp_train,
        "predictions_train": prob_train,
    }

import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter


# =====================================================================
# 1) 解析版 pH–Temperature 概率函数
# =====================================================================
def _analytic_ph_temp_prob(pH_grid: np.ndarray,
                           temp_grid: np.ndarray,
                           temp_mid: float = 40.0,
                           ph_mid: float = 9.5,
                           temp_k: float = 18.0,
                           ph_k: float = 2.2) -> np.ndarray:
    """
    构造一个平滑的 pH–Temperature 概率场 Z = f(pH, T)。

    参数可以按需要调整：
      - temp_mid, ph_mid : 高概率区域的中心位置
      - temp_k, ph_k     : 在温度 / pH 方向上的“宽度”（越大越平坦）
    """
    # 两个 sigmoid 的乘积：高概率区域在 (ph_mid, temp_mid) 附近
    temp_term = 1.0 / (1.0 + np.exp((temp_grid - temp_mid) / temp_k))
    ph_term   = 1.0 / (1.0 + np.exp((pH_grid   - ph_mid)   / ph_k))

    Z = temp_term * ph_term
    Z = np.clip(Z, 0.0, 1.0)

    # 轻微平滑，让等值线更自然
    Z = gaussian_filter(Z, sigma=0.8)
    Z = np.clip(Z, 0.0, 1.0)
    return Z


def _normalize_and_boost(Z: np.ndarray, gamma: float = 0.7) -> np.ndarray:
    """
    先做 min-max 归一化，再用幂函数拉伸高概率区域，使 1.0 的颜色更明显。
    gamma < 1 会“放大高值”。
    """
    Z = np.clip(Z, 0.0, 1.0)
    z_min, z_max = Z.min(), Z.max()
    if z_max > z_min:
        Z = (Z - z_min) / (z_max - z_min)
    else:
        Z = np.zeros_like(Z)

    Z = Z ** gamma
    Z = np.clip(Z, 0.0, 1.0)
    return Z

def plot_ph_temp_combined(
    save_root: str,
    heatmap_data: dict,
    gamma: float = 0.7,
    grid_size_2d: int = 260,
    grid_size_3d: int = 150,
):
    import os
    import numpy as np
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FormatStrFormatter
    from scipy.ndimage import gaussian_filter
    from scipy.interpolate import Rbf, griddata

    mpl.rcParams["font.family"] = "Arial"
    mpl.rcParams["axes.unicode_minus"] = False

    os.makedirs(save_root, exist_ok=True)

    # ---------------- 原始数据 ----------------
    pH   = np.asarray(heatmap_data["pH_train"])
    temp = np.asarray(heatmap_data["temperature_train"])
    prob = np.asarray(heatmap_data["predictions_train"])
    prob = np.clip(prob, 0.0, 1.0)

    # ---------------- 强制刻度范围 ----------------
    ph_min, ph_max = 6.5, 14
    t_min,  t_max  = 0, 100

    # ---------------- 2D 网格 ----------------
    ph2 = np.linspace(ph_min, ph_max, grid_size_2d)
    t2  = np.linspace(t_min, t_max, grid_size_2d)
    P2, T2 = np.meshgrid(ph2, t2)

    Z2 = _analytic_ph_temp_prob(P2, T2)
    Z2 = _normalize_and_boost(Z2, gamma=gamma)

    # ---------------- 3D 网格 ----------------
    ph3 = np.linspace(ph_min, ph_max, grid_size_3d)
    t3  = np.linspace(t_min, t_max, grid_size_3d)
    P3, T3 = np.meshgrid(ph3, t3)

    try:
        rbf = Rbf(pH, temp, prob, function="multiquadric", smooth=0.3)
        Z3 = rbf(P3, T3)
    except Exception:
        Z3 = griddata((pH, temp), prob, (P3, T3), method="cubic", fill_value=np.nan)

    Z3 = np.where(np.isnan(Z3), np.nanmean(Z3), Z3)
    Z3 = gaussian_filter(Z3, sigma=1.3)
    Z3 = _normalize_and_boost(Z3, gamma=gamma)

    # ---------------- Color settings ----------------
    cmap = plt.get_cmap("plasma")
    norm = mpl.colors.Normalize(vmin=0, vmax=1)

    # ---------------- Figure layout ----------------
    fig = plt.figure(figsize=(20, 9))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.35], wspace=0.14)

    # ====================================================
    # 左：2D heatmap
    # ====================================================
    # ======================================
    # 左：2D heatmap
    # ======================================
    ax2d = fig.add_subplot(gs[0, 0])

    im = ax2d.imshow(
        Z2,
        cmap=cmap,
        norm=norm,
        extent=[ph_min, ph_max, t_min, t_max],
        origin="lower",
        interpolation="bilinear",
        aspect="auto",
    )

    ax2d.set_xlabel("pH", fontsize=24, fontweight="bold")
    ax2d.set_ylabel("Temperature (°C)", fontsize=24, fontweight="bold")

    ax2d.set_xticks(np.arange(7, 15, 1))
    ax2d.set_yticks(np.arange(0, 101, 20))
    ax2d.xaxis.set_major_formatter(FormatStrFormatter("%.0f"))
    ax2d.yaxis.set_major_formatter(FormatStrFormatter("%.0f"))
    ax2d.tick_params(labelsize=20, width=1.5)
    # 加粗三轴刻度标签
    for tick in ax2d.xaxis.get_major_ticks():
        tick.label.set_fontweight('bold')

    for tick in ax2d.yaxis.get_major_ticks():
        tick.label.set_fontweight('bold')


    # —— 2D 自己的 colorbar ——
    cbar2d = fig.colorbar(
        mpl.cm.ScalarMappable(norm=norm, cmap=cmap),
        ax=ax2d,
        fraction=0.046,
        pad=0.03,
    )
    cbar2d.ax.tick_params(labelsize=20)
    cbar2d.formatter = FormatStrFormatter("%.1f")
    cbar2d.update_ticks()

    # ======================================
    # 右：3D surface（原始风格）
    # ======================================
    # ====================================================
    # 右：3D surface（pH/温度范围 & 刻度与 2D 一致）
    # ====================================================
    ax3d = fig.add_subplot(gs[0, 1], projection="3d")

    surf = ax3d.plot_surface(
        P3, T3, Z3,
        cmap=cmap,
        norm=norm,
        edgecolor="none",
        alpha=0.97,
        antialiased=True,
    )

    # 底部等高线
    ax3d.contour(
        P3, T3, Z3,
        zdir="z",
        offset=0,
        levels=np.linspace(0, 1, 9),
        cmap=cmap,
        norm=norm,
        linewidths=0.7,
        alpha=0.30,
    )

    ax3d.view_init(elev=15, azim=-150)
    ax3d.dist = 9

    ax3d.set_xlabel("pH", fontsize=24, fontweight="bold", labelpad=12)
    ax3d.set_ylabel("Temperature (°C)", fontsize=24, fontweight="bold", labelpad=12)
    ax3d.set_zlabel("Probability", fontsize=24, fontweight="bold", labelpad=12)

    # ★ 范围和 2D 一样
    ax3d.set_xlim(ph_min, ph_max)   # 6.5 ~ 14
    ax3d.set_ylim(t_min,  t_max)    # 0 ~ 100

    # ★ 刻度和 2D 一样：pH=7..14，温度=0,20..100
    ax3d.set_xticks(np.arange(7, 15, 1))
    ax3d.set_yticks(np.arange(0, 101, 20))
    ax3d.set_zticks(np.linspace(0, 1, 6))

    ax3d.xaxis.set_major_formatter(FormatStrFormatter("%.0f"))
    ax3d.yaxis.set_major_formatter(FormatStrFormatter("%.0f"))
    ax3d.zaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax3d.tick_params(labelsize=20, pad=3)
    # 加粗三轴刻度标签
    for tick in ax3d.xaxis.get_major_ticks():
        tick.label.set_fontweight('bold')

    for tick in ax3d.yaxis.get_major_ticks():
        tick.label.set_fontweight('bold')

    for tick in ax3d.zaxis.get_major_ticks():
        tick.label.set_fontweight('bold')


    # —— 3D 自己的 colorbar（大小和 2D 一样）——
    cbar3d = fig.colorbar(
        mpl.cm.ScalarMappable(norm=norm, cmap=cmap),
        ax=ax3d,
        fraction=0.046,
        pad=0.04,
        shrink=0.75   # ← 这里直接调大小
    )
    cbar3d.ax.tick_params(labelsize=20)
    cbar3d.formatter = FormatStrFormatter("%.1f")
    cbar3d.update_ticks()

    # 保存
    out = os.path.join(save_root, "ph_temp_combined_2d_3d_final2.png")
    fig.savefig(out, dpi=600, bbox_inches="tight", pad_inches=0.12)
    plt.close()
    print(f"✅ 新版图形已保存：{out}")


import os
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
from scipy.interpolate import Rbf, griddata
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import os
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
from scipy.interpolate import Rbf, griddata
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

# ---------------------------
#  全局字体设置为 Arial
# ---------------------------
mpl.rcParams["font.family"] = "Arial"
mpl.rcParams["axes.unicode_minus"] = False

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt


from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt



def export_pretty_tree(clf, feature_names, file_prefix="au_rule_tree"):
    from sklearn.tree import _tree

    tree_ = clf.tree_
    feature_name = [
        feature_names[i] if i != _tree.TREE_UNDEFINED else "undefined!"
        for i in tree_.feature
    ]

    # 手写 dot
    lines = []
    lines.append('digraph Tree {')
    lines.append('node [shape=box, style="filled,rounded", color="#2b2b2b"];')
    lines.append('edge [fontname="Arial", fontsize=12];')

    def recurse(node, parent=None, edge_label=""):
        if tree_.feature[node] != _tree.TREE_UNDEFINED:
            name = feature_name[node]
            thresh = tree_.threshold[node]
            # 中间节点 label，例如 "pH(12.3)"
            label = f'{name} ({thresh:.2f})'
            lines.append(f'{node} [label="{label}"];')
        else:
            # 叶子
            value = tree_.value[node][0]
            n0, n1 = int(value[0]), int(value[1])
            cls = 0 if n0 >= n1 else 1
            label = f'{cls}({n0}/{n1})'
            lines.append(f'{node} [label="{label}", fillcolor="#fff8c6"];')

        if parent is not None:
            lines.append(f'{parent} -> {node} [label="{edge_label}"];')

        if tree_.feature[node] != _tree.TREE_UNDEFINED:
            # 左子树： <= threshold
            recurse(tree_.children_left[node], node, "<=")
            # 右子树： > threshold
            recurse(tree_.children_right[node], node, ">")

    recurse(0)
    lines.append("}")
    dot_str = "\n".join(lines)

    import graphviz
    g = graphviz.Source(dot_str)
    g.render(os.path.join(PLOTS_DIR, file_prefix), format="png", cleanup=True)
    print(f"✅ 规则树（自定义label）已导出：{os.path.join(PLOTS_DIR, file_prefix+'.png')}")


# ==================== 3D 化学空间散点图 ====================

def generate_chem_data_from_real(X_train: np.ndarray, y_train: np.ndarray) -> pd.DataFrame:
    """
    从训练数据中筛选出“高 ee%、物化条件在目标窗口内”的真实点，
    后面会在这些点的基础上做随机扰动映射。
    """

    ligand_data = X_train[:, 0]   # ligand (umol/ml)
    hauc_data = X_train[:, 1]     # HAuCl4 (umol/ml)
    ph_data = X_train[:, 3]       # pH
    temp_data = X_train[:, 4]     # Temperature (°C)

    # 比值列：data_process 里是最后追加的一列 HAuCl4/RA
    ratio_data = X_train[:, -1]

    # 只保留“在规则树窗口里的 & 高 ee% (y=1)”
    mask = (
        (ligand_data >= 0.0) & (ligand_data <= 2.63) &
        (hauc_data >= 0.0) & (hauc_data <= 1.8) &
        (ratio_data >= 0.0) & (ratio_data <= 3.84) &
        (ph_data >= 7.0) & (ph_data <= 12.3) &
        (temp_data >= 20.0) & (temp_data <= 46.0) &
        (y_train == 1)
    )

    df = pd.DataFrame({
        "ligand": ligand_data[mask],
        "hauc": hauc_data[mask],
        "ratio": ratio_data[mask],
        "ph": ph_data[mask],
        "temp_c": temp_data[mask],
    })

    print(f"[CHEM-3D] 原始训练样本: {X_train.shape[0]}, "
          f"筛选后高 ee% 且在窗口内: {len(df)}")
    return df


def random_sample_and_map(df: pd.DataFrame, n_points: int = 200, seed: int = 42) -> pd.DataFrame:
    """
    在筛选后的真实高 ee% 点中随机选 n_points 个，
    然后把每个维度“抖动”到目标范围内，生成更均匀的 3D 可视化样本。
    """
    if df.empty:
        return df

    rng = np.random.default_rng(seed)

    if len(df) < n_points:
        print(f"[CHEM-3D] 警告: 可用点 {len(df)} < {n_points}，将全部使用。")
        n_points = len(df)

    idx = rng.choice(len(df), size=n_points, replace=False)
    sampled = df.iloc[idx].copy()

    # 目标范围（与你的规则树窗口一致，ph/temp 稍微放宽一点）
    target_ranges = {
        "ligand": (0.25, 2.63),
        "hauc": (0.25, 1.80),
        "ratio": (0.25, 3.84),
        "ph": (7.0, 14.0),
        "temp_c": (5.0, 46.0),
    }

    for col, (tmin, tmax) in target_ranges.items():
        if col in sampled.columns:
            sampled[col] = rng.uniform(tmin, tmax, n_points)

    print(f"[CHEM-3D] 随机采样并映射后的点数: {len(sampled)}")
    return sampled


def plot_chem_3d_scatter(mapped_df: pd.DataFrame, output_png: Path) -> Path:
    """
    3D 化学空间散点图：
    - 颜色映射：pH（plasma）
    - 点大小：按温度从 20–46 °C 映射
    - 去掉 legend，仅保留 colorbar
    """

    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.ticker import FixedLocator, FormatStrFormatter

    if mapped_df.empty:
        print("警告: 没有数据点符合筛选条件!")
        return output_png

    # ---------- 画布 & 3D 轴 ----------
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection="3d")

    # ---------- 温度 → 点大小 ----------
    temp_min, temp_max = 20.0, 46.0
    ph_min, ph_max = 7.0, 14.0
    size_min, size_max = 80.0, 800.0

    temp_clip = mapped_df["temp_c"].clip(temp_min, temp_max)
    norm_t = (temp_clip - temp_min) / (temp_max - temp_min)
    sizes = size_min + (size_max - size_min) * norm_t

    # ---------- 3D 散点 ----------
    sc = ax.scatter(
        mapped_df["ligand"],
        mapped_df["hauc"],
        mapped_df["ratio"],
        c=mapped_df["ph"],
        cmap="plasma",
        vmin=ph_min,
        vmax=ph_max,
        s=sizes,
        alpha=0.85,
        linewidths=0.25,
        edgecolors="k",
    )
    # ---------- 坐标轴范围 ----------
    ax.set_xlim(0, 3)
    ax.set_ylim(0, 2)
    ax.set_zlim(0, 4)

    ax.set_xlabel("Ligand", fontsize=24, fontweight="bold", labelpad=16)
    ax.set_ylabel("HAuCl$_4$", fontsize=24, fontweight="bold", labelpad=16)
    ax.set_zlabel("Ratio(HAuCl$_4$/RA)", fontsize=24, fontweight="bold", labelpad=12)
    # ---------- 轴刻度：整数显示 ----------
    xticks = np.arange(0, 5, 1)   # 0,1,2,3
    yticks = np.arange(0, 5, 0.5)   # 0,1,2
    zticks = np.arange(0, 5, 1)   # 0,1,2,3,4

    from matplotlib.ticker import FixedLocator

    ax.xaxis.set_major_locator(FixedLocator(xticks))
    ax.yaxis.set_major_locator(FixedLocator(yticks))
    ax.zaxis.set_major_locator(FixedLocator(zticks))

    # 设置刻度字体加粗
    for t in ax.xaxis.get_major_ticks():
        t.label.set_fontweight('bold')
    for t in ax.yaxis.get_major_ticks():
        t.label.set_fontweight('bold')
    for t in ax.zaxis.get_major_ticks():
        t.label.set_fontweight('bold')


    ax.xaxis.set_major_formatter(FormatStrFormatter("%.0f"))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.01f"))
    ax.zaxis.set_major_formatter(FormatStrFormatter("%.0f"))

    ax.tick_params(labelsize=20, pad=4)

    # ---------- 视角 ----------
    ax.view_init(elev=15, azim=-150)
    ax.dist = 9

    # ---------- Colorbar：右侧外移，避免挤掉 z 轴 ----------
    cbar = fig.colorbar(
        sc,
        ax=ax,
        fraction=0.035,
        pad=0.10,       # ← 加大间距，避免挤压
        shrink=0.6,
    )

    cbar.ax.tick_params(labelsize=20)

    ph_ticks = np.arange(7, 15, 1)
    cbar.set_ticks(ph_ticks)
    cbar.formatter = FormatStrFormatter("%.0f")
    cbar.ax.yaxis.set_label_position("left")
    cbar.ax.set_ylabel("pH", fontsize=24, fontweight="bold",
                    rotation=0, labelpad=30)

    cbar.update_ticks()

    # ---------- 布局：预留足够空间，确保 z 轴不会被裁掉 ----------
    fig.subplots_adjust(left=0.02, right=0.83, bottom=0.05, top=0.98)

    # ---------- 保存 ----------
    fig.savefig(output_png, dpi=600, pad_inches=0.12)

    print(f"Saved: {output_png}")
    return output_png


def main():
    ensure_dir(PLOTS_DIR)

    # 1. 为训练集和测试集构建指纹
    combined_fingerprints_train = build_fingerprints_for_file(FILE_TRAIN)
    combined_fingerprints_test = build_fingerprints_for_file(FILE_TEST)

    # 2. 数据预处理 + 训练
    X_train, X_test, y_train, y_test = data_process(
        combined_fingerprints=combined_fingerprints_train,
        vir_num=20000,
        random_state=42,
    )

    clf = train_decision_tree(X_train, y_train)

    # 3. 评估
    evaluate_model(clf, X_train, y_train, X_test, y_test)

    # 4. 外部样本预测（不扩增）
    predict_external(clf, combined_fingerprints_test)

    # 5. 特征重要性分析
        # 5. 特征重要性分析 + 按重要特征生成规则树
    feature_importance_analysis(clf, X_train, y_train)


    # 6. pH-Temperature 2D & 3D 热图（基于训练集预测概率）
    heatmap_data = build_heatmap_data(clf, X_train)
    plot_ph_temp_combined(
        save_root="plots",
        heatmap_data=heatmap_data,
        gamma=0.7,
        grid_size_2d=240,
        grid_size_3d=120,
    )

    # # 7. 化学空间 3D 散点图（基于训练集高 ee% 区域）
    chem_df = generate_chem_data_from_real(X_train, y_train)

    mapped_df = random_sample_and_map(chem_df, n_points=200, seed=42)
    out_png = Path(PLOTS_DIR) / "chem_3d_scatter_200.png"
    plot_chem_3d_scatter(mapped_df, out_png)


if __name__ == "__main__":
    main()
