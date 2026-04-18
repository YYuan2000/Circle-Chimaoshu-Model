import pandas as pd
import numpy as np
import statsmodels.api as sm
from pathlib import Path
import matplotlib.pyplot as plt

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
oscillation_range_threshold = 0.12   # 震荡允许的更宽波动区间：12%
trend_ratio_threshold = 0.35         # 净位移 / 总振幅，越小越不像单边趋势
min_sign_changes = 2                 # 至少发生 2 次方向切换
min_center_crosses = 2               # 至少发生 2 次穿越中枢
future_horizon = 5
shock_threshold = 0.08   # 未来5天内单日波动超过8%，视为疑似突发冲击

def count_sign_changes(values):
    values = np.asarray(values, dtype=float)
    nonzero = values[values != 0]
    if len(nonzero) < 2:
        return 0
    return int(np.sum(nonzero[1:] * nonzero[:-1] < 0))


def analyze_window(window):
    prices = window[close_col].to_numpy(dtype=float)
    anchor = prices.mean()
    min_price = prices.min()
    max_price = prices.max()
    price_range = max_price - min_price
    range_pct = price_range / anchor if anchor != 0 else np.nan
    net_move = abs(prices[-1] - prices[0])
    trend_ratio = net_move / price_range if price_range > 0 else 0

    daily_changes = np.diff(prices)
    sign_changes = count_sign_changes(np.sign(daily_changes))

    centered_prices = prices - anchor
    center_crosses = count_sign_changes(np.sign(centered_prices))
    signed_deviation_series = centered_prices / anchor if anchor != 0 else np.full_like(prices, np.nan)
    abs_deviation_series = np.abs(signed_deviation_series)
    window_volatility = np.std(signed_deviation_series, ddof=0)

    if len(prices) >= 2:
        returns = np.diff(prices) / prices[:-1]
        return_volatility = np.std(returns, ddof=0)
    else:
        return_volatility = np.nan

    return {
        "anchor": anchor,
        "min_price": min_price,
        "max_price": max_price,
        "range_pct": range_pct,
        "trend_ratio": trend_ratio,
        "sign_changes": sign_changes,
        "center_crosses": center_crosses,
        "end_signed_deviation": signed_deviation_series[-1],
        "end_abs_deviation": abs_deviation_series[-1],
        "max_abs_deviation": np.max(abs_deviation_series),
        "window_volatility": window_volatility,
        "return_volatility": return_volatility,
    }


def is_oscillation(metrics):
    return (
        metrics["range_pct"] <= oscillation_range_threshold
        and metrics["trend_ratio"] <= trend_ratio_threshold
        and metrics["sign_changes"] >= min_sign_changes
        and metrics["center_crosses"] >= min_center_crosses
    )


def deduplicate_overlapping_windows(result_df):
    if result_df.empty:
        return result_df.copy()

    ranked = result_df.sort_values(
        ["duration", "start_date"],
        ascending=[False, True]
    ).reset_index(drop=True)

    selected_rows = []

    for _, candidate in ranked.iterrows():
        overlaps_existing = any(
            not (
                candidate["end_date"] < existing["start_date"]
                or candidate["start_date"] > existing["end_date"]
            )
            for existing in selected_rows
        )

        if not overlaps_existing:
            selected_rows.append(candidate)

    deduped = pd.DataFrame(selected_rows)
    return deduped.sort_values("start_date").reset_index(drop=True)


# ========= 5. 提取样本 =========
sideways_samples = []
oscillation_samples = []

for start in range(len(df) - min_days - future_horizon + 1):    # 无需设置最大横盘长度
    for duration in range(min_days, max_days + 1):
        end = start + duration - 1
        future_end = end + future_horizon

        if future_end >= len(df):
            continue

        window = df.iloc[start:end+1]
        future = df.iloc[end+1:future_end+1]

        metrics = analyze_window(window)

        # 暂时不剔除未来波动过大的样本，先保证横盘样本数量足够
        # if (future["ret"].abs() > shock_threshold).any():
        #     continue

        future_mean = future[close_col].mean()
        future_signed_deviation_5d = (future_mean - metrics["anchor"]) / metrics["anchor"]
        future_abs_deviation_5d = abs(future_signed_deviation_5d)

        sample = {
            "start_date": window[date_col].iloc[0],
            "end_date": window[date_col].iloc[-1],
            "duration": duration,
            "anchor": metrics["anchor"],
            "min_price": metrics["min_price"],
            "max_price": metrics["max_price"],
            "range_pct": metrics["range_pct"],
            "trend_ratio": metrics["trend_ratio"],
            "sign_changes": metrics["sign_changes"],
            "center_crosses": metrics["center_crosses"],
            "end_signed_deviation": metrics["end_signed_deviation"],
            "end_abs_deviation": metrics["end_abs_deviation"],
            "max_abs_deviation": metrics["max_abs_deviation"],
            "window_volatility": metrics["window_volatility"],
            "return_volatility": metrics["return_volatility"],
            "future_mean_5d": future_mean,
            "future_signed_deviation_5d": future_signed_deviation_5d,
            "future_abs_deviation_5d": future_abs_deviation_5d,
            "deviation_5d": future_abs_deviation_5d
        }

        if metrics["range_pct"] <= range_threshold:
            sideways_samples.append(sample)

        if is_oscillation(metrics):
            oscillation_samples.append(sample)

sideways_result = pd.DataFrame(sideways_samples)
oscillation_result = pd.DataFrame(oscillation_samples)
sideways_raw_count = len(sideways_result)
oscillation_raw_count = len(oscillation_result)

sideways_result = deduplicate_overlapping_windows(sideways_result)
oscillation_result = deduplicate_overlapping_windows(oscillation_result)

if len(sideways_result) > 0:
    sideways_periods = sideways_result[[
        "start_date", "end_date", "duration",
        "min_price", "max_price", "anchor", "range_pct",
        "trend_ratio", "sign_changes", "center_crosses",
        "end_signed_deviation", "max_abs_deviation",
        "window_volatility", "return_volatility"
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

if len(oscillation_result) > 0:
    oscillation_periods = oscillation_result[[
        "start_date", "end_date", "duration",
        "min_price", "max_price", "anchor", "range_pct",
        "trend_ratio", "sign_changes", "center_crosses",
        "end_signed_deviation", "max_abs_deviation",
        "window_volatility", "return_volatility"
    ]].copy()

    oscillation_periods = oscillation_periods.sort_values(
        ["duration", "start_date"],
        ascending=[False, True]
    ).reset_index(drop=True)

    print("\n=== 符合震荡定义的时间段 ===")
    print(oscillation_periods)

    oscillation_output_path = base_dir / "CRCL_oscillation_periods.csv"
    oscillation_periods.to_csv(oscillation_output_path, index=False, encoding="utf-8-sig")
    print(f"\n震荡时间段已保存到：{oscillation_output_path}")

if len(sideways_result) > 0:
    display_periods = sideways_periods.copy()
    display_periods["anchor"] = display_periods["anchor"].round(2)
    display_periods["min_price"] = display_periods["min_price"].round(2)
    display_periods["max_price"] = display_periods["max_price"].round(2)
    display_periods["range_pct"] = (display_periods["range_pct"] * 100).round(2)
    display_periods["trend_ratio"] = display_periods["trend_ratio"].round(2)
    display_periods["end_signed_deviation"] = (display_periods["end_signed_deviation"] * 100).round(2)
    display_periods["max_abs_deviation"] = (display_periods["max_abs_deviation"] * 100).round(2)
    display_periods["window_volatility"] = (display_periods["window_volatility"] * 100).round(2)
    display_periods["return_volatility"] = (display_periods["return_volatility"] * 100).round(2)

    print("\n=== 横盘时间段（格式化显示） ===")
    print(display_periods.to_string(index=False))

    # ===== 图1：价格走势 + 横盘区间 =====
    plt.figure(figsize=(12, 6))

    # 画价格线
    plt.plot(df[date_col], df[close_col], label="Close Price")

    # 标记横盘区间
    if len(sideways_result) > 0:
        for _, row in sideways_periods.iterrows():
            plt.axvspan(row["start_date"], row["end_date"], alpha=0.2)

    plt.title("CRCL Price with Sideways Periods Highlighted")
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.legend()
    figure1_path = figures_dir / "figure1.png"
    plt.savefig(figure1_path, dpi=300, bbox_inches="tight")
    print(f"图表 figure1 已保存到：{figure1_path}")

if len(oscillation_result) > 0:
    display_oscillation_periods = oscillation_periods.copy()
    display_oscillation_periods["anchor"] = display_oscillation_periods["anchor"].round(2)
    display_oscillation_periods["min_price"] = display_oscillation_periods["min_price"].round(2)
    display_oscillation_periods["max_price"] = display_oscillation_periods["max_price"].round(2)
    display_oscillation_periods["range_pct"] = (display_oscillation_periods["range_pct"] * 100).round(2)
    display_oscillation_periods["trend_ratio"] = display_oscillation_periods["trend_ratio"].round(2)
    display_oscillation_periods["end_signed_deviation"] = (display_oscillation_periods["end_signed_deviation"] * 100).round(2)
    display_oscillation_periods["max_abs_deviation"] = (display_oscillation_periods["max_abs_deviation"] * 100).round(2)
    display_oscillation_periods["window_volatility"] = (display_oscillation_periods["window_volatility"] * 100).round(2)
    display_oscillation_periods["return_volatility"] = (display_oscillation_periods["return_volatility"] * 100).round(2)

    print("\n=== 震荡时间段（格式化显示） ===")
    print(display_oscillation_periods.to_string(index=False))

print("\n横盘样本数：", len(sideways_result))
print("震荡样本数：", len(oscillation_result))
print(f"横盘原始窗口数：{sideways_raw_count}，去重后：{len(sideways_result)}")
print(f"震荡原始窗口数：{oscillation_raw_count}，去重后：{len(oscillation_result)}")

if len(oscillation_result) > 0:
    # ===== 图2：价格走势 + 震荡区间 =====
    plt.figure(figsize=(12, 6))
    plt.plot(df[date_col], df[close_col], label="Close Price")

    for _, row in oscillation_periods.iterrows():
        plt.axvspan(row["start_date"], row["end_date"], color="orange", alpha=0.2)

    plt.title("CRCL Price with Oscillation Periods Highlighted")
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.legend()
    figure2_path = figures_dir / "figure2.png"
    plt.savefig(figure2_path, dpi=300, bbox_inches="tight")
    print(f"图表 figure2 已保存到：{figure2_path}")

if len(oscillation_result) > 0:
    # ===== 图3：duration vs deviation =====
    plt.figure(figsize=(8, 5))
    plt.scatter(oscillation_result["duration"], oscillation_result["deviation_5d"], label="Oscillation Samples")

    if len(oscillation_result) >= 2:
        # 至少两个点时再拟合趋势线
        z = np.polyfit(oscillation_result["duration"], oscillation_result["deviation_5d"], 1)
        p = np.poly1d(z)
        plt.plot(oscillation_result["duration"], p(oscillation_result["duration"]), label="Trend Line")

    plt.xlabel("Duration (days)")
    plt.ylabel("Future Deviation (5d)")
    plt.title("Oscillation Duration vs Future Deviation")
    plt.legend()
    figure3_path = figures_dir / "figure3.png"
    plt.savefig(figure3_path, dpi=300, bbox_inches="tight")
    print(f"图表 figure3 已保存到：{figure3_path}")

if len(oscillation_result) < 10:
    print("震荡样本太少，当前参数下很难做有效回归。建议放宽震荡区间阈值，或降低方向切换/中枢穿越要求。")
else:
    print("\n样本预览：")
    print(oscillation_result.head())

    # ========= 6. 回归 1：最小模型 =========
    print("\n========== 回归 1：deviation_5d ~ duration ==========")
    X1 = sm.add_constant(oscillation_result["duration"])
    y = oscillation_result["deviation_5d"]

    model1 = sm.OLS(y, X1).fit()
    print(model1.summary())

    # ========= 7. 回归 2：加入震荡强度控制 =========
    print("\n========== 回归 2：deviation_5d ~ duration + range_pct + trend_ratio ==========")
    X2 = oscillation_result[["duration", "range_pct", "trend_ratio"]]
    X2 = sm.add_constant(X2)

    model2 = sm.OLS(y, X2).fit()
    print(model2.summary())

    # ========= 8. 保存结果 =========
    output_path = base_dir / "CRCL_oscillation_test_result.csv"
    oscillation_result.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"\n样本结果已保存到：{output_path}")

if len(sideways_result) > 0 or len(oscillation_result) > 0:
    plt.show()
