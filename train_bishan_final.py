import os
import math
import random
from copy import deepcopy
from datetime import datetime
import gc
import pickle

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns # 引入 seaborn 用于统计图

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split

# ================= 配置区域 =================
CONFIG = {
    "file_path": "bishan_data.csv",       # 璧山数据文件
    "test_file_path": None,               # 如果有独立测试集可在此添加，否则为 None
    "encoding": "gbk",                  # 璧山数据通常为 utf-8，如果乱码请改为 'gbk'
    "resample_freq": "5min",             # 重采样频率：30min, 1h, 5min 等

    # 数据划分设置
    "test_size": 0.2,                     # 测试集比例
    "shuffle_split": False,               # 是否打乱数据进行划分

    # 业务目标：预测未来1天
    "lookback_days": 7,
    "predict_days": 1,
    "stride": 1,   

    # 模型参数
    "hidden_dim": 64,
    "num_layers": 2,
    "dropout": 0.1,
    "teacher_forcing_ratio": 0.1,

    # 优化参数
    "batch_size": 32,
    "epochs": 50,
    "learning_rate": 0.002,
    "weight_decay": 1e-5,
    "patience": 10,
    "min_delta": 1e-4,

    # 数据清洗参数
    "zero_threshold": 5,                          # 判定为0的阈值
    "max_zero_interpolation_steps": 4,            # 【新】允许插值的最大连续低值点数 (4个点=2小时)。超过此长度的低值视为长期停机/故障，标记为NaN

    "seed": 42,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "result_dir": None,
}


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


class BishanDataProcessor:
    def __init__(self, config):
        self.config = config
        self.feature_scaler = StandardScaler()
        self.target_scaler = StandardScaler()
        # 【关键修改】：直接指定目标列为 '总管瞬时流量'
        self.target_cols = ["总管瞬时流量"] 
        self.feature_cols = None

    def load_and_merge_raw(self):
        """加载璧山数据"""
        dfs = []
        files = [self.config["file_path"]]
        if self.config.get("test_file_path"):
            files.append(self.config["test_file_path"])
        
        print("📂 开始加载璧山数据...")
        
        target_columns = None

        for f in files:
            if not os.path.exists(f):
                print(f"⚠️ 文件不存在，跳过: {f}")
                continue
            
            print(f"   正在读取: {f}")
            try:
                # 检测分隔符，CSV通常是逗号
                df = pd.read_csv(f, encoding=self.config["encoding"], low_memory=False)
                
                # 统一时间列名，假设第一列是时间，或者列名为'时间'
                time_col = df.columns[0]
                if time_col != "timestamp":
                    df.rename(columns={time_col: "timestamp"}, inplace=True)
                
                if "timestamp" not in df.columns:
                    raise ValueError(f"文件 {f} 中未找到时间列")
                
                # 预处理时间
                df["timestamp"] = pd.to_datetime(df["timestamp"])
                
                # 内存优化：转 float32
                numeric_cols = df.select_dtypes(include=[np.float64, np.int64]).columns
                df[numeric_cols] = df[numeric_cols].astype(np.float32)
                
                dfs.append(df)
                print(f"   ✅ 读取完成: {df.shape}")
                
            except Exception as e:
                print(f"   ❌ 读取失败 {f}: {e}")
                import traceback
                traceback.print_exc()

        if not dfs:
            raise FileNotFoundError("未找到任何有效数据文件")
            
        print("🔄 正在合并数据...")
        df_all = pd.concat(dfs, ignore_index=True)
        del dfs
        gc.collect()
        
        print("🔄 正在排序去重...")
        df_all = df_all.sort_values("timestamp").reset_index(drop=True)
        df_all = df_all.set_index("timestamp")
        
        # 去重
        before_dup = len(df_all)
        df_all = df_all[~df_all.index.duplicated(keep='first')]
        after_dup = len(df_all)
        if before_dup != after_dup:
            print(f"   去重: 移除 {before_dup - after_dup} 条重复时间戳")
        
        print(f"✅ 数据合并完成，总行数: {len(df_all)}, 列数: {len(df_all.columns)}")
        return df_all

    def build_base_features(self, df):
        """
        适配璧山数据的特征构建
        1. 目标：直接使用 '总管瞬时流量'
        2. 辅助特征：'总管压力', '运行泵数量'
        """
        df = df.copy()
        
        # 1. 确认目标列存在
        if "总管瞬时流量" not in df.columns:
            raise ValueError("数据中缺少关键列: '总管瞬时流量'")
        
        # 为了确保后续处理统一，我们创建一个副本列名为 Total_Flow 或者直接保留原名
        # 这里我们保留原名，但在内部逻辑中将其视为 Target
        # 注意：self.target_cols 已经在 __init__ 中设置为 ["总管瞬时流量"]
        
        # 2. 构建 Target_Pressure (目标压力/总管压力)
        pressure_col = "总管压力"
        if pressure_col not in df.columns:
            # 备选：寻找其他压力列
            pressure_candidates = [c for c in df.columns if "压力" in c]
            if pressure_candidates:
                pressure_col = pressure_candidates[0]
            else:
                raise ValueError("未找到压力列")
        
        df["Target_Pressure"] = df[pressure_col]

        # 3. 构建 运行泵数量
        # 璧山列名: 泵运行1, 泵运行2, ..., 泵运行6 (通常 1表示运行, 0表示停止)
        pump_status_cols = [f"泵运行{i}" for i in range(1, 7)]
        existing_pump_cols = [c for c in pump_status_cols if c in df.columns]
        
        if existing_pump_cols:
            # 假设 >0.5 即为运行
            df["运行泵数量"] = (df[existing_pump_cols] > 0.5).sum(axis=1)
        else:
            df["运行泵数量"] = 0

        # 只保留需要的列，节省内存
        # 注意：这里必须包含 self.target_cols 中的列
        cols_to_keep = list(self.target_cols) + ["Target_Pressure", "运行泵数量"]
        # 确保列存在
        cols_to_keep = [c for c in cols_to_keep if c in df.columns]
        
        out = df[cols_to_keep].copy()
        return out

    def _detect_fake_zeros(self, series, zero_threshold=5, window_size=6):
        """识别假0 (同绵阳逻辑，仅参考)"""
        fake_zero_mask = pd.Series(False, index=series.index)
        zeros = series <= zero_threshold
        
        if len(series) < 2 * window_size + 1:
            return fake_zero_mask

        for i in range(window_size, len(series) - window_size):
            if zeros.iloc[i]: 
                before = series.iloc[i - window_size : i]
                after = series.iloc[i + 1 : i + 1 + window_size]
                
                before_mean = before.mean()
                after_mean = after.mean()
                
                if (before_mean > zero_threshold * 10) and (after_mean > zero_threshold * 10):
                    fake_zero_mask.iloc[i] = True
                    
        return fake_zero_mask

    def clean_and_resample_global(self, df):
        """
        全局清洗与重采样：
        1. 负值/极值 -> NaN
        2. 低值智能处理：短时插值，长时标记NaN
        3. 重采样
        """
        out = df.copy()
        zero_threshold = self.config.get("zero_threshold", 5)
        max_interp_steps = self.config.get("max_zero_interpolation_steps", 4)
        
        target_col = self.target_cols[0] # "总管瞬时流量"

        # --- 1. 基础清洗：负值 -> NaN & 极值 -> NaN ---
        if target_col in out.columns:
            s = out[target_col].copy()
            s[s < 0] = np.nan
            # 极值处理
            q_low, q_high = s.quantile([0.001, 0.999])
            s[(s < q_low) | (s > q_high)] = np.nan
            out[target_col] = s

        # --- 2. 核心清洗：低值/假0 智能处理 ---
        if target_col in out.columns:
            # A. 识别所有低值点 (<= threshold)
            is_low = (out[target_col] <= zero_threshold)
            
            if is_low.any():
                # B. 创建分组ID，用于识别连续段
                groups = (~is_low).cumsum()
                
                # C. 统计每个低值连续段的长度
                low_groups = groups[is_low]
                
                if not low_groups.empty:
                    counts = low_groups.value_counts()
                    
                    # D. 区分短期低值和长期低值
                    long_zero_group_ids = counts[counts > max_interp_steps].index
                    
                    long_zero_mask = pd.Series(False, index=out.index)
                    short_zero_mask = pd.Series(False, index=out.index)
                    
                    for gid in long_zero_group_ids:
                        long_zero_mask[groups == gid] = True
                    
                    short_zero_mask = is_low & (~long_zero_mask)
                    
                    # E. 执行策略
                    
                    # 【策略1】：短期低值 -> 插值
                    out.loc[short_zero_mask, target_col] = np.nan
                    out[target_col] = out[target_col].interpolate(method='linear', limit_area='inside')
                    
                    # 【策略2】：长期低值 -> 保持为 NaN
                    out.loc[long_zero_mask, target_col] = np.nan

        # --- 3. 重采样 (保留NaN) ---
        freq = self.config["resample_freq"]
        res = pd.DataFrame(index=out.resample(freq).mean().index)
        
        # 目标列重采样
        res[target_col] = out[target_col].resample(freq).mean()
        
        # 压力重采样
        if "Target_Pressure" in out.columns:
             res["Target_Pressure"] = out["Target_Pressure"].resample(freq).mean()
        
        # 泵状态重采样 (取最后状态或众数，这里用 last)
        if "运行泵数量" in out.columns:
            res["运行泵数量"] = out["运行泵数量"].resample(freq).last()
        
        return res

    def add_time_features(self, df):
        out = df.copy()
        out["hour"] = out.index.hour
        out["dayofweek"] = out.index.dayofweek
        out["is_weekend"] = (out["dayofweek"] >= 5).astype(int)
        out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24)
        out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24)
        out["dow_sin"] = np.sin(2 * np.pi * out["dayofweek"] / 7)
        out["dow_cos"] = np.cos(2 * np.pi * out["dayofweek"] / 7)
        return out

    def add_lag_rolling_features(self, df):
        out = df.copy()
        # 【关键修改】：基于 '总管瞬时流量' 和 'Target_Pressure' 做特征
        base_vars = [self.target_cols[0]] 
        if "Target_Pressure" in out.columns:
            base_vars.append("Target_Pressure")
            
        lags = [1, 6, 12, 24, 48, 96] 
        rolls = [6, 12, 24, 48, 96]

        for col in base_vars:
            for lag in lags:
                out[f"{col}_lag_{lag}"] = out[col].shift(lag)

            out[f"{col}_diff_1"] = out[col].diff(1)
            out[f"{col}_diff_6"] = out[col].diff(6)

            for w in rolls:
                out[f"{col}_roll_mean_{w}"] = out[col].rolling(w).mean()
                out[f"{col}_roll_std_{w}"] = out[col].rolling(w).std()
                out[f"{col}_roll_min_{w}"] = out[col].rolling(w).min()
                out[f"{col}_roll_max_{w}"] = out[col].rolling(w).max()

        # 泵状态滞后特征
        for col in ["运行泵数量"]:
            if col in out.columns:
                out[f"{col}_lag_1"] = out[col].shift(1)
                out[f"{col}_lag_6"] = out[col].shift(6)

        out = out.replace([np.inf, -np.inf], np.nan)
        return out

    def fit_scalers(self, df_train_clean):
        self.feature_scaler.fit(df_train_clean[self.feature_cols].values)
        # 拟合目标列 Scaler
        self.target_scaler.fit(df_train_clean[self.target_cols].values)

    def transform_df(self, df):
        if len(df) == 0:
            return np.array([]), np.array([])
        X = self.feature_scaler.transform(df[self.feature_cols].values)
        Y = self.target_scaler.transform(df[self.target_cols].values)
        return X, Y

    def inverse_transform_targets(self, arr):
        arr = np.asarray(arr)
        if arr.size == 0:
            return arr
        if arr.ndim == 2:
            return self.target_scaler.inverse_transform(arr)
        elif arr.ndim == 3:
            shape = arr.shape
            flat = arr.reshape(-1, shape[-1])
            inv = self.target_scaler.inverse_transform(flat)
            return inv.reshape(shape)
        else:
            raise ValueError("只支持2维或3维数组反归一化")

    def make_sequences(self, x_array, y_array):
        freq_minutes = int(self.config["resample_freq"].replace("min", ""))
        points_per_day = (24 * 60) // freq_minutes

        lookback_steps = self.config["lookback_days"] * points_per_day
        horizon_steps = self.config["predict_days"] * points_per_day
        stride = self.config["stride"]

        X, Y = [], []
        total_len = len(x_array)

        if total_len == 0:
            return np.array([]), np.array([])

        for i in range(0, total_len - lookback_steps - horizon_steps + 1, stride):
            x_seq = x_array[i:i + lookback_steps]
            y_seq = y_array[i + lookback_steps:i + lookback_steps + horizon_steps]
            
            # 如果序列中任何位置存在 NaN，则丢弃该样本
            if np.isnan(x_seq).any() or np.isnan(y_seq).any():
                continue
                
            X.append(x_seq)
            Y.append(y_seq)

        if len(X) == 0:
            return np.array([]), np.array([])

        return np.array(X, dtype=np.float32), np.array(Y, dtype=np.float32)


# ================= 模型定义 (与之前相同) =================

class SeqDataset(Dataset):
    def __init__(self, X, Y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.Y = torch.tensor(Y, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx]


class Encoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, dropout):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )

    def forward(self, x):
        outputs, (hidden, cell) = self.lstm(x)
        return hidden, cell


class Decoder(nn.Module):
    def __init__(self, output_dim, hidden_dim, num_layers, dropout):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=output_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x, hidden, cell):
        out, (hidden, cell) = self.lstm(x, (hidden, cell))
        pred = self.fc(out)
        return pred, hidden, cell


class Seq2SeqModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, dropout, output_dim=1):
        super().__init__()
        self.encoder = Encoder(input_dim, hidden_dim, num_layers, dropout)
        self.decoder = Decoder(output_dim, hidden_dim, num_layers, dropout)
        self.output_dim = output_dim

    def forward(self, src, target_len, tgt=None, teacher_forcing_ratio=0.0):
        batch_size = src.size(0)
        hidden, cell = self.encoder(src)
        decoder_input = torch.zeros(batch_size, 1, self.output_dim, device=src.device)
        outputs = []

        for t in range(target_len):
            out, hidden, cell = self.decoder(decoder_input, hidden, cell)
            outputs.append(out)
            use_teacher_forcing = (tgt is not None) and (random.random() < teacher_forcing_ratio)
            if use_teacher_forcing:
                decoder_input = tgt[:, t:t+1, :]
            else:
                decoder_input = out

        outputs = torch.cat(outputs, dim=1)
        return outputs


class EarlyStopping:
    def __init__(self, patience=10, min_delta=1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.best = None
        self.counter = 0
        self.stop = False

    def step(self, val):
        if self.best is None:
            self.best = val
            return False
        if val < self.best - self.min_delta:
            self.best = val
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.stop = True
        return self.stop
    
    def reset(self):
        self.best = None
        self.counter = 0
        self.stop = False


def weighted_mse_loss(pred, target, flow_weight=1.0):
    # pred/target shape: [B, T, 1]
    flow_loss = ((pred[:, :, 0] - target[:, :, 0]) ** 2).mean()
    return flow_weight * flow_loss


def evaluate(model, loader, device, processor):
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_trues = []

    with torch.no_grad():
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            pred = model(batch_x, target_len=batch_y.size(1), tgt=None, teacher_forcing_ratio=0.0)
            loss = weighted_mse_loss(pred, batch_y)

            total_loss += loss.item() * len(batch_x)
            all_preds.append(pred.cpu().numpy())
            all_trues.append(batch_y.cpu().numpy())

    if len(all_preds) == 0:
        return {"loss": 0, "flow_mae": 0, "flow_rmse": 0, "y_pred_inv": np.array([]), "y_true_inv": np.array([]), "abs_errors": np.array([])}

    avg_loss = total_loss / len(loader.dataset)
    y_pred = np.concatenate(all_preds, axis=0)
    y_true = np.concatenate(all_trues, axis=0)

    y_pred_inv = processor.inverse_transform_targets(y_pred)
    y_true_inv = processor.inverse_transform_targets(y_true)

    # 计算指标，索引为 0 (因为 target_cols 只有一个元素)
    flow_mae = mean_absolute_error(y_true_inv[:, :, 0].reshape(-1), y_pred_inv[:, :, 0].reshape(-1))
    flow_rmse = math.sqrt(mean_squared_error(y_true_inv[:, :, 0].reshape(-1), y_pred_inv[:, :, 0].reshape(-1)))

    # 【新增】计算每个时间点的绝对误差，展平为一维数组用于统计
    abs_errors = np.abs(y_true_inv[:, :, 0] - y_pred_inv[:, :, 0]).reshape(-1)

    return {
        "loss": avg_loss,
        "flow_mae": flow_mae,
        "flow_rmse": flow_rmse,
        "y_pred_inv": y_pred_inv,
        "y_true_inv": y_true_inv,
        "abs_errors": abs_errors
    }


def plot_prediction_cases(y_true_inv, y_pred_inv, save_path, num_cases=5, title_prefix="Test"):
    if len(y_true_inv) == 0:
        return
    indices = np.linspace(0, len(y_true_inv) - 1, min(num_cases, len(y_true_inv)), dtype=int)

    plt.rcParams["font.sans-serif"] = ["SimHei"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.figure(figsize=(18, 3 * len(indices)))

    for i, idx in enumerate(indices):
        plt.subplot(len(indices), 1, i + 1)
        plt.plot(y_true_inv[idx, :, 0], label="真实流量")
        plt.plot(y_pred_inv[idx, :, 0], label="预测流量", linestyle="--")
        plt.title(f"{title_prefix} Case {i+1} - Instant Flow")
        plt.legend(); plt.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()


def plot_fold_error_stats(abs_errors, save_path, title_prefix="Fold"):
    """
    绘制误差统计图
    """
    if len(abs_errors) == 0:
        return

    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.hist(abs_errors, bins=50, edgecolor='black', alpha=0.7)
    plt.title(f'{title_prefix} - Error Distribution')
    plt.xlabel('Absolute Error')
    plt.ylabel('Frequency')
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.boxplot(abs_errors)
    plt.title(f'{title_prefix} - Error Box Plot')
    plt.ylabel('Absolute Error')
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()


def save_model_info(model, processor, config, save_dir):
    """
    保存模型权重、处理器和配置信息
    """
    ensure_dir(save_dir)
    
    # 保存模型权重
    model_path = os.path.join(save_dir, "model_weights.pth")
    torch.save(model.state_dict(), model_path)
    
    # 保存处理器（包含标准化器）
    processor_path = os.path.join(save_dir, "processor.pkl")
    with open(processor_path, 'wb') as f:
        pickle.dump(processor, f)
    
    # 保存配置
    config_path = os.path.join(save_dir, "config.pkl")
    with open(config_path, 'wb') as f:
        pickle.dump(config, f)
    
    # 保存配置的文本版本便于查看
    config_txt_path = os.path.join(save_dir, "config.txt")
    with open(config_txt_path, 'w', encoding='utf-8') as f:
        for key, value in config.items():
            f.write(f"{key}: {value}\n")
    
    print(f"✅ 模型信息已保存到: {save_dir}")
    print(f"  - 模型权重: {model_path}")
    print(f"  - 数据处理器: {processor_path}")
    print(f"  - 配置文件: {config_txt_path}")


def main():
    set_seed(CONFIG["seed"])
    device = torch.device(CONFIG["device"])
    print(f"🚀 Device: {device}")

    if CONFIG["result_dir"] is None:
        result_dir = f"results_bishan_simple_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    else:
        result_dir = CONFIG["result_dir"]
    ensure_dir(result_dir)
    print(f"📁 结果目录: {result_dir}")

    processor_temp = BishanDataProcessor(CONFIG)
    
    gc.collect()
    
    df_raw_all = processor_temp.load_and_merge_raw()
    
    print("🔄 正在构建基础业务特征...")
    df_base_feat = processor_temp.build_base_features(df_raw_all)
    
    del df_raw_all
    gc.collect()
    
    print("🔄 正在对合并数据进行全局基础清洗...")
    df_all_base = processor_temp.clean_and_resample_global(df_base_feat)
    
    del df_base_feat
    gc.collect()
    
    print(f"✅ 基础清洗完成，大小: {df_all_base.shape}")
    
    # 添加时间特征和滞后滚动特征
    print("🔄 正在添加时间特征...")
    df_with_time = processor_temp.add_time_features(df_all_base)
    
    print("🔄 正在添加滞后滚动特征...")
    df_all_ready = processor_temp.add_lag_rolling_features(df_with_time)
    
    del df_with_time
    gc.collect()
    
    # 分离特征列（除了目标列之外的所有列）
    processor_temp.feature_cols = [c for c in df_all_ready.columns if c not in processor_temp.target_cols]
    print(f"📋 特征列数量: {len(processor_temp.feature_cols)}")
    
    # 数据划分：90%训练，10%测试
    test_size = CONFIG["test_size"]
    shuffle_split = CONFIG["shuffle_split"]
    
    print(f"🔄 正在按 {1-test_size:.0%}:{test_size:.0%} 划分训练集和测试集...")
    
    # 使用时间顺序划分（如果不打乱）或随机划分（如果打乱）
    if shuffle_split:
        # 随机划分
        indices = np.arange(len(df_all_ready))
        train_indices, val_indices = train_test_split(
            indices, 
            test_size=test_size, 
            random_state=CONFIG["seed"], 
            shuffle=True
        )
    else:
        # 时间顺序划分（保持时间顺序）
        split_point = int(len(df_all_ready) * (1 - test_size))
        train_indices = np.arange(0, split_point)
        val_indices = np.arange(split_point, len(df_all_ready))
    
    # 准备训练和验证数据集
    df_train = df_all_ready.iloc[train_indices]
    df_val = df_all_ready.iloc[val_indices]
    
    print(f"📈 训练集大小: {len(df_train)} ({len(df_train)/len(df_all_ready)*100:.1f}%)")
    print(f"📉 测试集大小: {len(df_val)} ({len(df_val)/len(df_all_ready)*100:.1f}%)")
    
    # 拟合缩放器（仅使用训练集）
    print("🔄 正在拟合数据缩放器...")
    processor_temp.fit_scalers(df_train)
    
    # 转换训练集和验证集
    X_train, Y_train = processor_temp.transform_df(df_train)
    X_val, Y_val = processor_temp.transform_df(df_val)
    
    # 创建序列数据
    print("🔄 正在创建序列数据...")
    X_train_seq, Y_train_seq = processor_temp.make_sequences(X_train, Y_train)
    X_val_seq, Y_val_seq = processor_temp.make_sequences(X_val, Y_val)
    
    print(f"📈 序列训练集: X={X_train_seq.shape}, Y={Y_train_seq.shape}")
    print(f"📉 序列测试集: X={X_val_seq.shape}, Y={Y_val_seq.shape}")
    
    # 创建数据加载器
    train_dataset = SeqDataset(X_train_seq, Y_train_seq)
    val_dataset = SeqDataset(X_val_seq, Y_val_seq)
    
    train_loader = DataLoader(train_dataset, batch_size=CONFIG["batch_size"], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=CONFIG["batch_size"], shuffle=False)
    
    # 初始化模型
    input_dim = X_train_seq.shape[-1]
    output_dim = Y_train_seq.shape[-1]
    
    model = Seq2SeqModel(
        input_dim=input_dim,
        hidden_dim=CONFIG["hidden_dim"],
        num_layers=CONFIG["num_layers"],
        dropout=CONFIG["dropout"],
        output_dim=output_dim
    ).to(device)
    
    optimizer = torch.optim.AdamW(
        model.parameters(), 
        lr=CONFIG["learning_rate"], 
        weight_decay=CONFIG["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    
    early_stopping = EarlyStopping(patience=CONFIG["patience"], min_delta=CONFIG["min_delta"])
    
    print(f"🏋️ 开始训练，共 {CONFIG['epochs']} 轮...")
    
    best_val_loss = float('inf')
    best_model_state = None
    
    train_losses = []
    val_losses = []
    
    for epoch in range(CONFIG["epochs"]):
        # 训练阶段
        model.train()
        total_train_loss = 0.0
        
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            
            optimizer.zero_grad()
            
            pred = model(
                batch_x, 
                target_len=batch_y.size(1), 
                tgt=batch_y, 
                teacher_forcing_ratio=CONFIG["teacher_forcing_ratio"]
            )
            
            loss = weighted_mse_loss(pred, batch_y)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            total_train_loss += loss.item() * len(batch_x)
        
        avg_train_loss = total_train_loss / len(train_loader.dataset)
        
        # 验证阶段
        eval_result = evaluate(model, val_loader, device, processor_temp)
        avg_val_loss = eval_result["loss"]
        flow_mae = eval_result["flow_mae"]
        flow_rmse = eval_result["flow_rmse"]
        
        train_losses.append(avg_train_loss)
        val_losses.append(avg_val_loss)
        
        # 更新学习率
        scheduler.step(avg_val_loss)
        
        # 保存最佳模型
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_model_state = deepcopy(model.state_dict())
        
        # 早停检查
        if early_stopping.step(avg_val_loss):
            print(f"Early stopping at epoch {epoch+1}")
            break
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch+1}/{CONFIG['epochs']}] - Train Loss: {avg_train_loss:.6f}, Val Loss: {avg_val_loss:.6f}, Flow MAE: {flow_mae:.4f}, Flow RMSE: {flow_rmse:.4f}")
    
    print(f"✅ 训练完成！最佳验证损失: {best_val_loss:.6f}")
    
    # 加载最佳模型
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    
    # 在测试集上评估
    final_eval_result = evaluate(model, val_loader, device, processor_temp)
    
    print(f"🎯 最终测试结果:")
    print(f"   - 测试损失: {final_eval_result['loss']:.6f}")
    print(f"   - Flow MAE: {final_eval_result['flow_mae']:.4f}")
    print(f"   - Flow RMSE: {final_eval_result['flow_rmse']:.4f}")
    
    # 保存模型信息
    save_model_info(model, processor_temp, CONFIG, result_dir)
    
    # 绘制训练曲线
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Val Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    
    plt.subplot(1, 2, 2)
    plt.plot(val_losses, label='Validation Loss', color='orange')
    plt.title('Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    loss_plot_path = os.path.join(result_dir, "training_loss_curve.png")
    plt.savefig(loss_plot_path, dpi=200, bbox_inches="tight")
    plt.close()
    
    # 绘制预测示例
    plot_prediction_cases(
        final_eval_result['y_true_inv'], 
        final_eval_result['y_pred_inv'], 
        os.path.join(result_dir, "prediction_examples.png"),
        num_cases=5,
        title_prefix="Test"
    )
    
    # 绘制误差统计图
    plot_fold_error_stats(
        final_eval_result['abs_errors'],
        os.path.join(result_dir, "error_statistics.png"),
        title_prefix="Test"
    )
    
    # 保存测试结果到CSV
    results_df = pd.DataFrame({
        'metric': ['val_loss', 'flow_mae', 'flow_rmse'],
        'value': [final_eval_result['loss'], final_eval_result['flow_mae'], final_eval_result['flow_rmse']]
    })
    results_path = os.path.join(result_dir, "test_results.csv")
    results_df.to_csv(results_path, index=False)
    print(f"✅ 测试结果已保存至: {results_path}")
    
    print(f"🎉 训练和评估完成！结果已保存至: {result_dir}")


if __name__ == "__main__":
    main()