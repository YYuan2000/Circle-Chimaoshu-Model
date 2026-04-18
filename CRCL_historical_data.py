import pandas as pd
import numpy as np
import statsmodels.api as sm
from pathlib import Path

# ========= 1. 读取数据 =========
base_dir = Path(__file__).resolve().parent
figures_dir = base_dir / "figures"
figures_dir.mkdir(exist_ok=True)

file_path = base_dir / "HistoricalData_CRCL.csv"

df = pd.read_csv(file_path)

print("原始列名：", df.columns.tolist())

# 统一列名为小写，方便处理
df.columns = [c.lower().strip() for c in df.columns]

# ========= 2. 自动识别日期列和收盘价列 =========
# 你常见的列名可能是 date / datetime / close / adj close
date_candidates = ["date", "datetime", "time"]
close_candidates = ["close", "adj close", "adj_close", "closing price"]

date_col = None
close_col = None

for c in date_candidates:
    if c in df.columns:
        date_col = c
        break

for c in close_candidates:
    if c in df.columns:
        close_col = c
        break

if date_col is None:
    raise ValueError(f"没找到日期列，请检查列名。当前列名：{df.columns.tolist()}")

if close_col is None:
    raise ValueError(f"没找到收盘价列，请检查列名。当前列名：{df.columns.tolist()}")

print(f"识别到日期列: {date_col}")
print(f"识别到收盘价列: {close_col}")

# ========= 3. 基础清洗 =========
df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
df["close"] = df["close"].astype(str).str.replace("$", "", regex=False)
df[close_col] = pd.to_numeric(df[close_col], errors="coerce")

df = df[[date_col, close_col]].dropna().copy()
df = df.sort_values(date_col).reset_index(drop=True)

# 日收益率
df["ret"] = df[close_col].pct_change()

print("\n清洗后前5行：")
print(df.head())

# ========= 4. 参数设置 =========
min_days = 7
max_days = 20
range_threshold = 0.05   # 横盘阈值：5%
future_horizon = 5
shock_threshold = 0.08   # 未来5天内单日波动超过8%，视为疑似突发冲击

# ========= 5. 提取样本 =========
samples = []

for start in range(len(df) - min_days - future_horizon + 1):    # 无需设置最大横盘长度
    for duration in range(min_days, max_days + 1):
        end = start + duration - 1
        future_end = end + future_horizon

        if future_end >= len(df):
            continue

        window = df.iloc[start:end+1]
        future = df.iloc[end+1:future_end+1]

        anchor = window[close_col].mean()
        range_pct = (window[close_col].max() - window[close_col].min()) / anchor

        # 横盘条件
        if range_pct > range_threshold:
            continue

        # 暂时不剔除未来波动过大的样本，先保证横盘样本数量足够
        # if (future["ret"].abs() > shock_threshold).any():
        #     continue

        future_mean = future[close_col].mean()
        deviation_5d = abs(future_mean - anchor) / anchor

        samples.append({
            "start_date": window[date_col].iloc[0],
            "end_date": window[date_col].iloc[-1],
            "duration": duration,
            "anchor": anchor,
            "min_price": window[close_col].min(),
            "max_price": window[close_col].max(),
            "range_pct": range_pct,
            "future_mean_5d": future_mean,
            "deviation_5d": deviation_5d
        })

result = pd.DataFrame(samples)

if len(result) > 0:
    sideways_periods = result[[
        "start_date", "end_date", "duration",
        "min_price", "max_price", "anchor", "range_pct"
    ]].copy()

    sideways_periods = sideways_periods.sort_values(
        ["duration", "start_date"],
        ascending=[False, True]
    ).reset_index(drop=True)

    print("\n=== 符合横盘定义的时间段 ===")
    print(sideways_periods)

    sideways_output_path = base_dir / "CRCL_sideways_periods.csv"
    sideways_periods.to_csv(sideways_output_path, index=False, encoding="utf-8-sig")
    print(f"\n横盘时间段已保存到：{sideways_output_path}")

if len(result) > 0:
    display_periods = sideways_periods.copy()
    display_periods["anchor"] = display_periods["anchor"].round(2)
    display_periods["min_price"] = display_periods["min_price"].round(2)
    display_periods["max_price"] = display_periods["max_price"].round(2)
    display_periods["range_pct"] = (display_periods["range_pct"] * 100).round(2)

    print("\n=== 横盘时间段（格式化显示） ===")
    print(display_periods.to_string(index=False))

    import matplotlib.pyplot as plt

    # ===== 图1：价格走势 + 横盘区间 =====
    plt.figure(figsize=(12, 6))

    # 画价格线
    plt.plot(df[date_col], df[close_col], label="Close Price")

    # 标记横盘区间
    if len(result) > 0:
        for _, row in sideways_periods.iterrows():
            plt.axvspan(row["start_date"], row["end_date"], alpha=0.2)

    plt.title("CRCL Price with Sideways Periods Highlighted")
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.legend()
    figure1_path = figures_dir / "figure1.png"
    plt.savefig(figure1_path, dpi=300, bbox_inches="tight")
    print(f"图表 figure1 已保存到：{figure1_path}")

print("\n样本数：", len(result))

if len(result) > 0:
    # ===== 图2：duration vs deviation =====
    plt.figure(figsize=(8, 5))
    plt.scatter(result["duration"], result["deviation_5d"], label="Samples")

    if len(result) >= 2:
        # 至少两个点时再拟合趋势线
        z = np.polyfit(result["duration"], result["deviation_5d"], 1)
        p = np.poly1d(z)
        plt.plot(result["duration"], p(result["duration"]), label="Trend Line")

    plt.xlabel("Duration (days)")
    plt.ylabel("Future Deviation (5d)")
    plt.title("Duration vs Future Deviation")
    plt.legend()
    figure2_path = figures_dir / "figure2.png"
    plt.savefig(figure2_path, dpi=300, bbox_inches="tight")
    print(f"图表 figure2 已保存到：{figure2_path}")

if len(result) < 10:
    print("样本太少，当前参数下很难做有效回归。建议放宽横盘阈值，比如改成 0.06 或 0.07。")
else:
    print("\n样本预览：")
    print(result.head())

    # ========= 6. 回归 1：最小模型 =========
    print("\n========== 回归 1：deviation_5d ~ duration ==========")
    X1 = sm.add_constant(result["duration"])
    y = result["deviation_5d"]

    model1 = sm.OLS(y, X1).fit()
    print(model1.summary())

    # ========= 7. 回归 2：加入横盘紧密度控制 =========
    print("\n========== 回归 2：deviation_5d ~ duration + range_pct ==========")
    X2 = result[["duration", "range_pct"]]
    X2 = sm.add_constant(X2)

    model2 = sm.OLS(y, X2).fit()
    print(model2.summary())

    # ========= 8. 保存结果 =========
    output_path = base_dir / "CRCL_sideways_test_result.csv"
    result.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"\n样本结果已保存到：{output_path}")

if len(result) > 0:
    plt.show()
