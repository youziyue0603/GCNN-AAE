"""
54 组数据 - DeepChem + VSG_ID 增强 + 多模型消融实验脚本

功能：
- 从 gold_data_loader.xlsm 读取 features_c / features_d / labels
- 使用 DeepChem ConvMolFeaturizer + GraphConvModel 提取三类分子指纹并拼接
- 使用原始 notebook 的 VSG_ID 算法进行数据增强（vir_num: 0 / 2k / 5k / 20k / 50k）
- 训练多种分类器（XGBoost / Logistic / SVC / RF / DT / KNN / GBE）
- 记录：
    * 每个 vir_num 下各模型的 ACC / F1 / MCC
    * 每个 vir_num 的总体训练时间
    * vir_num = 0 和 20000 时 XGBoost 的 PR 曲线数据
- 输出：
    * ablation_results.csv
    * ablation_results.xlsx
    * predictions_probabilities.pkl
    * experiment_log.txt

与原始 notebook 相比：
- 保持核心逻辑完全一致（尤其是 VSG_ID 的数学形式）
- 新增：
    * 全局随机种子设置（保证结果可复现）
    * train_test_split(stratify=y_b)，保证类别分布稳定
"""

# ==================== 导入依赖 ====================

import os
import random
from datetime import datetime
import pickle
import warnings

import numpy as np
import pandas as pd
from rdkit import Chem
from deepchem.feat import ConvMolFeaturizer
import deepchem as dc

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    matthews_corrcoef,
    accuracy_score,
    f1_score,
    make_scorer,
    precision_recall_curve,
)
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

# ===== 全局随机种子（保证结果可复现）=====
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# ==================== 全局配置 ====================

FILE_PATH = "gold_data_loader.xlsm"
LOG_FILE = "experiment_log.txt"
CSV_METRICS_FILE = "ablation_results.csv"
PKL_PROBA_FILE = "predictions_probabilities.pkl"
EXCEL_RESULTS_FILE = "ablation_results.xlsx"

# 消融实验的虚拟样本数设置
VIR_NUMS = [0, 2000, 5000, 20000, 50000]

# 用于导出 PR 曲线的目标模型
TARGET_MODEL_FOR_PR = "XGBoost"

# 全局变量：指纹特征（在 main 中构建一次，在 data_process 中复用）
combined_fingerprints = None


# ==================== 工具函数：日志输出 ====================

def log_print(msg: str) -> None:
    """同时打印到终端和写入 log 文件"""
    print(msg)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(msg + "\n")


# ==================== 步骤1 & 2: 加载 SMILES + 提取图卷积特征 ====================

def load_smiles_from_excel(file_path: str):
    """从 Excel 中加载 features_d 中的 Solvent / Ligand / RA SMILES"""
    xlsm_data = pd.ExcelFile(file_path)
    features_d_df = pd.read_excel(xlsm_data, sheet_name="features_d")

    smiles_solvent = features_d_df["Solvent"].tolist()
    smiles_ligand = features_d_df["Ligand"].tolist()
    smiles_ra = features_d_df["RA"].tolist()

    return smiles_solvent, smiles_ligand, smiles_ra


def build_conv_fingerprints(file_path: str) -> np.ndarray:
    """
    使用 DeepChem ConvMolFeaturizer + GraphConvModel 提取三个组分的分子指纹，
    并按样本逐行拼接成 combined_fingerprints。
    """
    print("=" * 60)
    print("步骤1: 加载 SMILES 数据")
    print("=" * 60)

    smiles_solvent, smiles_ligand, smiles_ra = load_smiles_from_excel(file_path)
    n_samples = len(smiles_solvent)
    print(f"加载完成: {n_samples} 个样本")

    print("\n" + "=" * 60)
    print("步骤2: 提取分子图卷积特征")
    print("=" * 60)

    # SMILES -> RDKit Mol
    molecules_solvent = [Chem.MolFromSmiles(s) for s in smiles_solvent]
    molecules_ligand = [Chem.MolFromSmiles(s) for s in smiles_ligand]
    molecules_ra = [Chem.MolFromSmiles(s) for s in smiles_ra]

    featurizer = ConvMolFeaturizer()
    graphs_solvent = featurizer.featurize(molecules_solvent)
    graphs_ligand = featurizer.featurize(molecules_ligand)
    graphs_ra = featurizer.featurize(molecules_ra)

    def generate_fingerprint_vectors(graphs):
        """使用 GraphConvModel 生成指纹向量（原 notebook 逻辑）"""
        from deepchem.models import GraphConvModel

        model = GraphConvModel(
            n_tasks=1,
            mode="regression",
            batch_size=32,
            learning_rate=0.001,
        )
        dataset = dc.data.NumpyDataset(X=graphs)
        model.fit(dataset, nb_epoch=10)
        return model.predict(dataset)

    fingerprints_solvent = generate_fingerprint_vectors(graphs_solvent)
    fingerprints_ligand = generate_fingerprint_vectors(graphs_ligand)
    fingerprints_ra = generate_fingerprint_vectors(graphs_ra)

    print(f"Solvent 特征维度: {fingerprints_solvent.shape}")
    print(f"Ligand  特征维度: {fingerprints_ligand.shape}")
    print(f"RA      特征维度: {fingerprints_ra.shape}")

    combined = []
    for f_s, f_l, f_r in zip(
        fingerprints_solvent, fingerprints_ligand, fingerprints_ra
    ):
        combined.append(np.concatenate([f_s, f_l, f_r], axis=0))

    combined = np.array(combined)
    print(f"组合特征维度: {combined.shape}")
    return combined


# ==================== 步骤3: VSG_ID 数据扩充 ====================

def VSG_ID(X, y, virtual=True, affi=0.99, vir_num=20, method=2, seed1=42):
    """
    基于信息扩散原理生成虚拟样本（忠实保留原始 notebook 实现）：

    - 输入 X, y（这里 y 也参与扩散，之后再做阈值 -> y_b）
    - method=1: 隶属度变换
    - method=2: 循环迭代扩散（默认）
    """
    if not virtual or vir_num <= 0:
        return X, y

    dim_x = X.shape[1]
    data_ori = np.concatenate([X, y], axis=1)
    data = data_ori
    dimention = data.shape[1]

    if method == 1:
        # 方法1: 变换隶属度值
        num_sample = data.shape[0]
        mean = np.mean(data, 0)
        var = np.var(data, axis=0)

        num_l = []
        for i in range(dimention):
            num_l.append(np.sum(data[:, i] < mean[i]))
        N_l = np.array(num_l)
        skew_l = N_l / num_sample
        skew_u = 1 - skew_l

        affi_matrix = affi * np.ones(np.shape(data))
        data_vir1_all = data - skew_l * np.sqrt(-2 * var * np.log(affi_matrix))
        data_vir2_all = data + skew_u * np.sqrt(-2 * var * np.log(affi_matrix))

        p = int(np.ceil(vir_num / (2 * num_sample)) - 1)

        for _ in range(p):
            affi_matrix = affi_matrix - 0.01
            temp_vir1 = data - skew_l * np.sqrt(-2 * var * np.log(affi_matrix))
            temp_vir2 = data + skew_u * np.sqrt(-2 * var * np.log(affi_matrix))
            data_vir1_all = np.concatenate((data_vir1_all, temp_vir1))
            data_vir2_all = np.concatenate((data_vir2_all, temp_vir2))

        sample_list = [i for i in range(int(np.ceil(vir_num / 2)))]
        random_select1 = random.sample(sample_list, int(vir_num / 2))
        random_select2 = random.sample(sample_list, vir_num - int(vir_num / 2))

        data_vir1 = data_vir1_all[random_select1, :]
        data_vir2 = data_vir2_all[random_select2, :]
        data_new = np.concatenate((data_vir1, data, data_vir2))

        index = [i for i in range(len(data_new))]
        random.seed(seed1)
        random.shuffle(index)
        data_new = data_new[index]

    else:
        # 方法2: 循环迭代（推荐）
        num_sample = data.shape[0]
        num_total = [0]

        while num_total[-1] < vir_num + data_ori.shape[0]:
            mean = np.mean(data, 0)
            var = np.var(data, axis=0)

            num_l = []
            for i in range(dimention):
                num_l.append(np.sum(data[:, i] < mean[i]))

            N_l = np.array(num_l)
            skew_l = N_l / num_sample
            skew_u = 1 - skew_l

            affi_matrix = affi * np.ones(np.shape(data))
            data_vir_all = data + skew_u * np.sqrt(-2 * var * np.log(affi_matrix))
            data = np.concatenate((data, data_vir_all))
            num_total.append(data.shape[0])

        sample_list = [i for i in range(num_total[-2] + 1, num_total[-1])]
        random_unselect = random.sample(
            sample_list,
            num_total[-1]
            - num_total[-2]
            - (vir_num + data_ori.shape[0] - num_total[-2]),
        )
        data_select = np.delete(data, random_unselect, axis=0)

        index = [i for i in range(len(data_select))]
        random.shuffle(index)
        data_new = data_select[index]

    X_new = data_new[:, :dim_x]
    y_new = data_new[:, dim_x:]
    return X_new, y_new


# ==================== 步骤4: 数据提取与预处理 ====================

def data_extract_xls(file_path: str) -> pd.DataFrame:
    """从 Excel 中提取 features_c + labels，列名标准化为 x1..xn, y_1..y_m"""
    data_X = pd.read_excel(file_path, sheet_name="features_c")
    data_Y = pd.read_excel(file_path, sheet_name="labels")

    data = pd.concat([data_X, data_Y], axis=1)
    data = data.astype(float)
    data = data.reset_index(drop=True)

    data.columns = [
        f"x{n}" for n in range(1, data_X.shape[1] + 1)
    ] + [f"y_{n}" for n in range(1, data_Y.shape[1] + 1)]

    return data


def data_process(vir_num: int = 0, random_state: int = 42):
    """
    原始 notebook 的完整 data_process 函数：
    - 拼接 17 个物化特征 + combined_fingerprints（全局变量）
    - 使用 VSG_ID 生成虚拟样本（X 和 y 一起扩散）
    - 对物化特征做范围约束 / 二值化
    - 标签二值化: y_b = (y >= 0.5)
    - train_test_split（本版新增 stratify=y_b）
    """
    global combined_fingerprints

    test_size = 0.3
    df_data = data_extract_xls(FILE_PATH)
    features_c = df_data.iloc[:, :-1].values
    labels = df_data.iloc[:, -1].values

    if combined_fingerprints is None:
        raise RuntimeError("combined_fingerprints 尚未初始化，请先调用 build_conv_fingerprints().")

    # 拼接指纹特征
    combined_features = np.concatenate([features_c, combined_fingerprints], axis=1)

    # 保存原始的第 8 列（索引 8）
    has_col8 = combined_features.shape[1] > 8
    orig_col8 = combined_features[:, 8].copy() if has_col8 else None

    # 生成虚拟样本（X + y 一起）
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

    # 回填第 8 列为扩散前的原值（仅在 vir_num > 0 时生效）
    if has_col8 and physchem_cols > 8 and vir_num > 0:
        repeat_times = vir_num + 1
        expected_len = orig_col8.shape[0] * repeat_times
        if X.shape[0] == expected_len:
            X[:, 8] = np.repeat(orig_col8, repeat_times).astype(float)
        else:
            X[:, 8] = (
                np.clip(np.nan_to_num(X[:, 8], nan=0.0), 0.0, 1.0) >= 0.5
            ).astype(float)

    # 设置固定值与二值化（physchem 前 17 列）
    if physchem_cols > 5:
        X[:, 5] = 80.4  # dielectric constant

    bin_cols = [6, 7]
    for j in bin_cols:
        if physchem_cols > j:
            col = X[:, j]
            col = np.where(np.isnan(col), 0, col)
            col = np.clip(col, 0.0, 1.0)
            X[:, j] = (col >= 0.5).astype(float)

    # 连续变量范围限制
    min_values = [
        0.0, 0.0, 0.0, 7.0, 0.0, 80.4,
        0.0, 0.0, 0.0, -1.5, 18.0,
        0.0, 0.0, 0.0, 0.0, 0.0, -6.0,
    ]
    max_values = [
        100,    # 0  ligand
        100,    # 1  HAuCl4
        300,    # 2  RA
        14.0,   # 3  pH
        100.0,  # 4  temp
        80.4,   # 5  dielectric constant -> 固定值
        1.0,    # 6  solubility
        1.0,    # 7  charge potential
        1.0,    # 8  aromatic/aliphatic
        1.5,    # 9  Redox potential
        1000.0, # 10 Mw
        10.0,   # 11 H Donor
        20.0,   # 12 H Acceptor
        25.0,   # 13 Rotatable Bonds
        1000.0, # 14 Complexity
        250.0,  # 15 TPSA
        8.0,    # 16 xlogP3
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

    # 标签二值化
    y_b = (y >= 0.5).astype(int).reshape(-1)

    # 划分训练/测试（本版新增 stratify=y_b，保证类分布稳定）
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_b,
        test_size=test_size,
        random_state=random_state,
        stratify=y_b,
    )

    print(f"[INFO] 数据划分完成: train={len(X_train)}, test={len(X_test)}")
    return X_train, X_test, y_train, y_test


# ==================== 步骤5: 训练和评估多个分类器 ====================

def train_classifiers(vir_num: int = 0, use_cv: bool = True, save_probabilities: bool = True):
    """
    训练多个分类器并返回结果：

    Args:
        vir_num: 虚拟样本数量
        use_cv: 是否使用 5 折交叉验证（train 上）
        save_probabilities: 是否保存概率 / 得分（用于 ROC / PR）

    Returns:
        df_test: 测试集结果 DataFrame
        df_cv:   交叉验证结果 DataFrame（或 None）
        y_test:  测试集真实标签
        y_pred_proba_dict: {model_name: proba_array}
    """
    X_train, X_test, y_train, y_test = data_process(vir_num=vir_num)

    print(f"训练集: {X_train.shape[0]} 样本")
    print(f"测试集: {X_test.shape[0]} 样本")
    print(f"特征维度: {X_train.shape[1]}")

    # KNN 转 float32 工具
    to_float32 = FunctionTransformer(
        lambda a: a.astype(np.float32, copy=False),
        validate=False,
    )

    classifiers = {
        "XGBoost": XGBClassifier(
            n_estimators=300,
            max_depth=3,
            subsample=0.9,
            learning_rate=0.1,
            reg_alpha=0.0,
            reg_lambda=1.0,
            gamma=0.01,
            random_state=42,
            eval_metric="logloss",
            n_jobs=1,
        ),
        "Logistic": make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=1000,
                random_state=42,
                class_weight="balanced",
            ),
        ),
        "SVC": make_pipeline(
            StandardScaler(),
            SVC(
                kernel="rbf",
                probability=True,
                random_state=42,
                class_weight="balanced",
            ),
        ),
        "RF": RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_leaf=1,
            random_state=42,
            n_jobs=-1,
        ),
        "DecisionTree": DecisionTreeClassifier(
            max_depth=None,
            max_features=7,
            min_samples_leaf=3,
            criterion="gini",
            random_state=42,
        ),
        "KNN": make_pipeline(
            to_float32,
            StandardScaler(),
            KNeighborsClassifier(
                n_neighbors=5,
                algorithm="kd_tree",
                n_jobs=1,
            ),
        ),
        "GBE": GradientBoostingClassifier(random_state=42),
    }

    results_test = {
        "model": [],
        "ACC": [],
        "F1": [],
        "MCC": [],
    }

    results_cv = {
        "model": [],
        "ACC_CV_mean": [],
        "ACC_CV_std": [],
        "F1_CV_mean": [],
        "F1_CV_std": [],
        "MCC_CV_mean": [],
        "MCC_CV_std": [],
    }

    y_pred_proba_dict = {}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for name, clf in classifiers.items():
        print(f"\n训练 {name}...", end="")

        # ===== 交叉验证部分 =====
        if use_cv:
            mcc_scorer = make_scorer(matthews_corrcoef)
            scoring = {
                "accuracy": "accuracy",
                "f1": "f1_weighted",
                "mcc": mcc_scorer,
            }

            cv_results = cross_validate(
                clf,
                X_train,
                y_train,
                cv=cv,
                scoring=scoring,
                n_jobs=-1,
                return_train_score=False,
            )

            acc_cv_mean = cv_results["test_accuracy"].mean()
            acc_cv_std = cv_results["test_accuracy"].std()
            f1_cv_mean = cv_results["test_f1"].mean()
            f1_cv_std = cv_results["test_f1"].std()
            mcc_cv_mean = cv_results["test_mcc"].mean()
            mcc_cv_std = cv_results["test_mcc"].std()

            results_cv["model"].append(name)
            results_cv["ACC_CV_mean"].append(acc_cv_mean)
            results_cv["ACC_CV_std"].append(acc_cv_std)
            results_cv["F1_CV_mean"].append(f1_cv_mean)
            results_cv["F1_CV_std"].append(f1_cv_std)
            results_cv["MCC_CV_mean"].append(mcc_cv_mean)
            results_cv["MCC_CV_std"].append(mcc_cv_std)

        # ===== 测试集评估 =====
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)

        # 保存预测概率 / 得分（用于之后的 ROC / PR）
        if save_probabilities:
            try:
                y_proba = clf.predict_proba(X_test)[:, 1]
                y_pred_proba_dict[name] = y_proba
            except AttributeError:
                try:
                    y_proba = clf.decision_function(X_test)
                    # 归一化到 [0,1]
                    y_proba = (y_proba - y_proba.min()) / (
                        y_proba.max() - y_proba.min() + 1e-12
                    )
                    y_pred_proba_dict[name] = y_proba
                except Exception:
                    print(f" [Warning: {name} 不支持概率预测]", end="")

        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average="weighted")
        mcc = matthews_corrcoef(y_test, y_pred)

        results_test["model"].append(name)
        results_test["ACC"].append(acc)
        results_test["F1"].append(f1)
        results_test["MCC"].append(mcc)

        print(f" ACC={acc:.4f}, F1={f1:.4f}, MCC={mcc:.4f}")

    df_test = pd.DataFrame(results_test)
    df_cv = pd.DataFrame(results_cv) if use_cv else None

    if save_probabilities:
        return df_test, df_cv, y_test, y_pred_proba_dict
    else:
        return df_test, df_cv


# ==================== 主程序入口 ====================

if __name__ == "__main__":
    # 初始化 / 清空 log
    with open(LOG_FILE, "w", encoding="utf-8"):
        pass

    log_print("=" * 80)
    log_print("DeepChem 数据扩充消融实验（0k / 2k / 5k / 20k / 50k） - 54 组数据")
    log_print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log_print("=" * 80)

    # 先构建分子指纹（全局使用）
    combined_fingerprints = build_conv_fingerprints(FILE_PATH)

    all_results = []          # 每个 vir_num × 每个模型的 ACC / F1 / MCC
    all_probabilities = {}    # {vir_num: {'y_true': ..., 'y_pred_proba': {model: proba}}}
    time_records = []         # 每个 vir_num 的总体训练时间

    for i, vir_num in enumerate(VIR_NUMS):
        log_print(f"\n{'=' * 80}")
        log_print(f"实验 {i + 1}/{len(VIR_NUMS)}: vir_num = {vir_num}")
        log_print(f"{'=' * 80}")

        start_time = datetime.now()

        df_test, df_cv, y_test, y_pred_proba = train_classifiers(
            vir_num=vir_num,
            use_cv=True,
            save_probabilities=True,
        )

        end_time = datetime.now()
        elapsed = (end_time - start_time).total_seconds()

        # 记录时间
        time_records.append({
            "vir_num": vir_num,
            "train_time_sec": elapsed,
        })

        log_print(f"\n实验用时: {elapsed:.1f} 秒 (~ {elapsed / 60:.1f} 分钟)")

        # 保存预测概率和真实标签（用于后续 ROC / PR）
        all_probabilities[vir_num] = {
            "y_true": y_test,
            "y_pred_proba": y_pred_proba,
        }

        # 打印结果
        log_print("\n测试集结果:")
        log_print(df_test.to_string(index=False))

        if df_cv is not None:
            log_print("\n5 折交叉验证结果:")
            cv_display = df_cv.copy()
            for metric in ["ACC", "F1", "MCC"]:
                cv_display[f"{metric}_CV"] = cv_display.apply(
                    lambda row: f"{row[f'{metric}_CV_mean']:.4f}±{row[f'{metric}_CV_std']:.4f}",
                    axis=1,
                )
            log_print(
                cv_display[["model", "ACC_CV", "F1_CV", "MCC_CV"]].to_string(index=False)
            )

        # 汇总结果到 all_results
        for _, row in df_test.iterrows():
            all_results.append({
                "vir_num": vir_num,
                "model": row["model"],
                "ACC": row["ACC"],
                "F1": row["F1"],
                "MCC": row["MCC"],
                "train_time_sec": elapsed,  # 同一 vir_num 下所有模型共享总体训练时间
            })

    # ==================== 保存结果到 CSV ====================
    results_df = pd.DataFrame(all_results)
    results_df.to_csv(CSV_METRICS_FILE, index=False)

    # ==================== 保存预测概率（用于 ROC / PR）====================
    with open(PKL_PROBA_FILE, "wb") as f:
        pickle.dump(all_probabilities, f)

    log_print(f"\n预测概率已保存: {PKL_PROBA_FILE}")
    log_print("  格式: {vir_num: {'y_true': array, 'y_pred_proba': {model: array}}}")
    log_print("  用途: 绘制 ROC 曲线和 PR 曲线")

    # ==================== 统计汇总信息 ====================
    log_print(f"\n{'=' * 80}")
    log_print("所有实验完成 - 汇总统计")
    log_print(f"{'=' * 80}")

    summary = results_df.groupby("vir_num")[["ACC", "F1", "MCC"]].agg(["mean", "std"])
    log_print("\n平均性能:")
    log_print(summary.to_string())

    log_print("\n最佳配置:")
    for metric in ["ACC", "F1", "MCC"]:
        best_row = results_df.loc[results_df[metric].idxmax()]
        log_print(
            f"{metric}: {best_row['model']} with vir_num={best_row['vir_num']} "
            f"= {best_row[metric]:.4f}"
        )

    # ==================== 导出到 Excel ====================
    time_df = pd.DataFrame(time_records)  # 每个 vir_num 的训练时间

    # 准备 PR 曲线数据（vir_num = 0 与 20000，XGBoost 为例）
    pr_sheets = {}
    for vir in [0, 20000]:
        if vir not in all_probabilities:
            continue
        y_true = all_probabilities[vir]["y_true"]
        proba_dict = all_probabilities[vir]["y_pred_proba"]
        if TARGET_MODEL_FOR_PR not in proba_dict:
            continue
        y_score = proba_dict[TARGET_MODEL_FOR_PR]
        precision, recall, thresholds = precision_recall_curve(y_true, y_score)

        # precision / recall 长度 = len(thresholds) + 1，所以 thresholds 补一个 NaN
        pr_df = pd.DataFrame({
            "threshold": np.append(thresholds, np.nan),
            "precision": precision,
            "recall": recall,
        })
        label = f"{vir // 1000}k" if vir > 0 else "0k"
        sheet_name = f"PR_{TARGET_MODEL_FOR_PR}_{label}"
        pr_sheets[sheet_name] = pr_df

    with pd.ExcelWriter(EXCEL_RESULTS_FILE) as writer:
        # 所有模型的单次测试结果（含训练时间）
        results_df.to_excel(writer, sheet_name="metrics", index=False)
        # 不同 vir_num 的平均性能
        summary_reset = summary.copy()
        summary_reset.columns = [
            "_".join(col).strip() for col in summary_reset.columns
        ]
        summary_reset = summary_reset.reset_index()
        summary_reset.to_excel(writer, sheet_name="summary", index=False)
        # 每个 vir_num 的训练总时间
        time_df.to_excel(writer, sheet_name="train_time", index=False)
        # PR 曲线数据 (vir_num = 0 & 20000, XGBoost)
        for sheet_name, pr_df in pr_sheets.items():
            pr_df.to_excel(writer, sheet_name=sheet_name, index=False)

    log_print(f"\n结果已保存到 Excel: {EXCEL_RESULTS_FILE}")
    log_print("  - Sheet 'metrics'   : 各 vir_num & 各模型 ACC / F1 / MCC / 训练时间")
    log_print("  - Sheet 'summary'   : 每个 vir_num 上 ACC / F1 / MCC 的均值和标准差")
    log_print("  - Sheet 'train_time': 每个 vir_num 的总体训练时间（秒）")
    log_print(f"  - Sheet 'PR_{TARGET_MODEL_FOR_PR}_0k'   : 原始数据 PR 曲线")
    log_print(f"  - Sheet 'PR_{TARGET_MODEL_FOR_PR}_20k'  : 20k 增强数据 PR 曲线")

    log_print(f"\n{'=' * 80}")
    log_print(f"结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log_print("附加输出文件:")
    log_print(f"  - Log文件: {LOG_FILE}")
    log_print(f"  - CSV文件: {CSV_METRICS_FILE}")
    log_print(f"  - 概率文件: {PKL_PROBA_FILE}")
    log_print(f"  - Excel文件: {EXCEL_RESULTS_FILE}")
    log_print("=" * 80)
