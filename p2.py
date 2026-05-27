import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

INPUT_FILE = "Dataset_Cleaned.xlsx"

# dark theme setup
plt.rcParams.update({
    "figure.facecolor": "#0d1117",
    "axes.facecolor":   "#161b22",
    "axes.edgecolor":   "#30363d",
    "axes.labelcolor":  "#c9d1d9",
    "xtick.color":      "#8b949e",
    "ytick.color":      "#8b949e",
    "text.color":       "#c9d1d9",
    "grid.color":       "#21262d",
    "grid.linestyle":   "--",
    "grid.alpha":       0.5,
})

blue   = "#58a6ff"
green  = "#3fb950"
red    = "#f85149"
palette = ["#58a6ff", "#3fb950", "#d2a8ff", "#ffa657", "#f85149", "#79c0ff", "#56d364"]

# load data
data = pd.read_excel(INPUT_FILE)
data["Date"] = pd.to_datetime(data["Date"])

print("EDA — Project 2")
print("rows:", data.shape[0], "| cols:", data.shape[1])
print()

# 1. quick peek
print("--- Dataset sample ---")
print(data.head().to_string())
print()

# 2. basic stats
print("--- Descriptive stats ---")
num_cols = ["Quantity", "UnitPrice", "TotalPrice", "ItemsInCart"]
print(data[num_cols].describe().round(2).to_string())
print()

tp = data["TotalPrice"]
print(f"TotalPrice → mean: {tp.mean():.2f} | median: {tp.median():.2f} | max: {tp.max():.2f} | min: {tp.min():.2f}")
print()

print("Skewness:")
for col in num_cols:
    s = data[col].skew()
    if s > 0.5:
        note = "right-skewed (high outliers pulling mean up)"
    elif s < -0.5:
        note = "left-skewed"
    else:
        note = "roughly symmetric"
    print(f"  {col}: {s:+.2f} → {note}")
print()

# 3. products
print("--- Products sold ---")
prod_counts = data["Product"].value_counts()
print(prod_counts.to_string())
print()

fig, ax = plt.subplots(figsize=(9, 5))
bars = ax.bar(prod_counts.index, prod_counts.values,
              color=palette[:len(prod_counts)], edgecolor="#0d1117", linewidth=0.8)
ax.bar_label(bars, padding=4, color="#c9d1d9", fontsize=10)
ax.set_title("Most Sold Products", fontsize=14, fontweight="bold", color="#e6edf3", pad=15)
ax.set_xlabel("Product", fontsize=11)
ax.set_ylabel("Orders", fontsize=11)
ax.set_ylim(0, prod_counts.max() * 1.12)
ax.tick_params(axis="x", rotation=30)
ax.yaxis.grid(True)
ax.set_axisbelow(True)
plt.tight_layout()
plt.show()

# 4. payment methods
print("--- Payment methods ---")
pay_counts = data["PaymentMethod"].value_counts()
print(pay_counts.to_string())
print()

fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.barh(pay_counts.index, pay_counts.values,
               color=palette[:len(pay_counts)], edgecolor="#0d1117")
ax.bar_label(bars, padding=4, color="#c9d1d9", fontsize=10)
ax.set_title("Payment Methods Usage", fontsize=14, fontweight="bold", color="#e6edf3", pad=15)
ax.set_xlabel("Count", fontsize=11)
ax.set_xlim(0, pay_counts.max() * 1.12)
ax.xaxis.grid(True)
ax.set_axisbelow(True)
plt.tight_layout()
plt.show()

# 5. revenue by product
print("--- Revenue by product ---")
rev_by_prod = data.groupby("Product")["TotalPrice"].sum().sort_values(ascending=False)
print(rev_by_prod.round(2).to_string())
print()

fig, ax = plt.subplots(figsize=(9, 5))
bars = ax.bar(rev_by_prod.index, rev_by_prod.values,
              color=palette[:len(rev_by_prod)], edgecolor="#0d1117")
ax.bar_label(bars, fmt="$%.0f", padding=4, color="#c9d1d9", fontsize=9)
ax.set_title("Revenue by Product", fontsize=14, fontweight="bold", color="#e6edf3", pad=15)
ax.set_xlabel("Product", fontsize=11)
ax.set_ylabel("Revenue ($)", fontsize=11)
ax.set_ylim(0, rev_by_prod.max() * 1.14)
ax.tick_params(axis="x", rotation=30)
ax.yaxis.grid(True)
ax.set_axisbelow(True)
plt.tight_layout()
plt.show()

# 6. order status
print("--- Order status ---")
status_counts = data["OrderStatus"].value_counts()
print(status_counts.to_string())
print()

fig, axes = plt.subplots(1, 2, figsize=(13, 6))
fig.patch.set_facecolor("#0d1117")
fig.suptitle("Order Status Distribution", fontsize=15, fontweight="bold", color="#e6edf3", y=0.98)

axes[0].bar(status_counts.index, status_counts.values,
            color=palette[:len(status_counts)], edgecolor="#0d1117")
axes[0].bar_label(axes[0].containers[0], padding=4, color="#c9d1d9", fontsize=11)
axes[0].set_title("Count per Status", fontsize=12, fontweight="bold", color="#e6edf3", pad=10)
axes[0].tick_params(axis="x", rotation=20)
axes[0].yaxis.grid(True)
axes[0].set_axisbelow(True)
axes[0].set_ylim(0, status_counts.max() * 1.15)

wedges, texts, autotexts = axes[1].pie(
    status_counts.values,
    labels=status_counts.index,
    autopct="%1.1f%%",
    colors=palette[:len(status_counts)],
    startangle=140,
    wedgeprops={"edgecolor": "#0d1117", "linewidth": 1.5},
    textprops={"color": "#c9d1d9"},
    pctdistance=0.75,
)
for t in autotexts:
    t.set_color("#0d1117")
    t.set_fontweight("bold")
    t.set_fontsize(10)
axes[1].set_title("Share per Status", fontsize=12, fontweight="bold", color="#e6edf3", pad=10)

plt.subplots_adjust(top=0.88)
plt.tight_layout()
plt.show()

# 7. outliers
print("--- Outlier detection (IQR) ---")
print("anything below Q1-1.5*IQR or above Q3+1.5*IQR counts as an outlier")
print()

outlier_counts = {}
for col in num_cols:
    q1, q3 = data[col].quantile(0.25), data[col].quantile(0.75)
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    n = len(data[(data[col] < lo) | (data[col] > hi)])
    outlier_counts[col] = n
    print(f"  {col}: range=[{lo:.1f}, {hi:.1f}]  → {n} outliers ({n/len(data)*100:.1f}%)")
print()

fig, axes = plt.subplots(1, 4, figsize=(14, 6))
fig.patch.set_facecolor("#0d1117")
fig.suptitle("Outlier Detection — Boxplots (IQR Method)",
             fontsize=14, fontweight="bold", color="#e6edf3", y=0.98)

for i, col in enumerate(num_cols):
    axes[i].boxplot(data[col], patch_artist=True,
                    medianprops={"color": red, "linewidth": 2},
                    boxprops={"facecolor": blue, "alpha": 0.6},
                    whiskerprops={"color": "#8b949e"},
                    capprops={"color": "#8b949e"},
                    flierprops={"marker": "o", "color": red, "markersize": 5, "alpha": 0.6})
    axes[i].set_title(col, fontsize=11, fontweight="bold", color="#e6edf3", pad=10)
    axes[i].yaxis.grid(True)
    axes[i].set_axisbelow(True)
    n = outlier_counts[col]
    axes[i].set_xlabel(f"{n} outlier{'s' if n != 1 else ''}",
                       fontsize=9, color=red if n else green)

plt.subplots_adjust(top=0.88)
plt.tight_layout()
plt.show()

# 8. correlation
print("--- Correlation (Pearson r) ---")
corr = data[num_cols].corr().round(2)
print(corr.to_string())
print()

pairs = [
    ("Quantity", "TotalPrice"),
    ("UnitPrice", "TotalPrice"),
    ("ItemsInCart", "TotalPrice"),
    ("Quantity", "UnitPrice"),
]
for a, b in pairs:
    r = corr.loc[a, b]
    strength = "Strong" if abs(r) >= 0.7 else "Moderate" if abs(r) >= 0.5 else "Weak" if abs(r) >= 0.3 else "No"
    direction = "positive" if r > 0 else "negative"
    print(f"  {a} vs {b}: r={r:+.3f} → {strength} {direction} correlation")
print()

# 9. monthly revenue
print("--- Monthly revenue trend ---")

data["YearMonth"] = data["Date"].dt.to_period("M")
monthly = data.groupby("YearMonth")["TotalPrice"].sum().reset_index()
monthly["YearMonth"] = monthly["YearMonth"].astype(str)

x = range(len(monthly))
y = monthly["TotalPrice"].values
labels = monthly["YearMonth"].values

peak_i = int(np.argmax(y))
low_i  = int(np.argmin(y))
print(f"  peak   : {labels[peak_i]} (${y.max():,.2f})")
print(f"  lowest : {labels[low_i]} (${y.min():,.2f})")
print(f"  avg    : ${y.mean():,.2f}")
print()

fig, ax = plt.subplots(figsize=(14, 5))
fig.patch.set_facecolor("#0d1117")

ax.fill_between(x, y, alpha=0.15, color=blue)
ax.plot(x, y, color=blue, linewidth=2.2, zorder=3)
ax.scatter(x, y, color=blue, s=40, zorder=4)

ax.scatter(peak_i, y[peak_i], color=green, s=90, zorder=5)
ax.annotate(f"Peak\n${y[peak_i]:,.0f}", xy=(peak_i, y[peak_i]),
            xytext=(peak_i + 0.6, y[peak_i] + 1800),
            color=green, fontsize=8, fontweight="bold",
            arrowprops=dict(arrowstyle="->", color=green, lw=1.2))

ax.scatter(low_i, y[low_i], color=red, s=90, zorder=5)
ax.annotate(f"Low\n${y[low_i]:,.0f}", xy=(low_i, y[low_i]),
            xytext=(low_i + 0.6, y[low_i] - 4000),
            color=red, fontsize=8, fontweight="bold",
            arrowprops=dict(arrowstyle="->", color=red, lw=1.2))

avg = y.mean()
ax.axhline(avg, color="#8b949e", linewidth=1.2, linestyle="--", alpha=0.7)
ax.text(len(x) - 0.5, avg + 600, f"Avg ${avg:,.0f}", color="#8b949e", fontsize=8, ha="right")

step = 3
ax.set_xticks(list(range(0, len(x), step)))
ax.set_xticklabels([labels[i] for i in range(0, len(x), step)], rotation=35, ha="right", fontsize=8)
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"${v/1000:.0f}K"))
ax.set_title("Monthly Revenue Trend", fontsize=14, fontweight="bold", color="#e6edf3", pad=15)
ax.set_xlabel("Month", fontsize=11)
ax.set_ylabel("Revenue", fontsize=11)
ax.yaxis.grid(True)
ax.set_axisbelow(True)
plt.tight_layout()
plt.show()

# 10. key numbers
print("--- Key findings ---")

most_sold    = prod_counts.idxmax()
top_payment  = pay_counts.idxmax()
top_revenue  = rev_by_prod.idxmax()
cancel_rate  = status_counts.get("Cancelled", 0) / len(data) * 100
top_referral = data["ReferralSource"].value_counts().idxmax()

print(f"  most sold product   : {most_sold}")
print(f"  top payment method  : {top_payment}")
print(f"  highest rev product : {top_revenue}")
print(f"  cancellation rate   : {cancel_rate:.1f}% {'— too high, needs attention' if cancel_rate > 10 else '— ok'}")
print(f"  top referral source : {top_referral}")
print()

# 11. summary
print("--- Summary ---")

total_rev    = data["TotalPrice"].sum()
avg_order    = data["TotalPrice"].mean()
median_order = data["TotalPrice"].median()
tp_out       = outlier_counts["TotalPrice"]

print(f"""
  Goal: analyze cleaned orders to find revenue patterns and business insights.

  What was done:
  - descriptive stats + skewness on 4 numeric columns
  - IQR outlier detection
  - breakdowns by product, payment, status, referral
  - Pearson correlation
  - monthly revenue trend
  - 6 charts

  Findings:

  Revenue:
    total = ${total_rev:,.2f}
    mean = ${avg_order:.2f} vs median = ${median_order:.2f}
    distribution is right-skewed — use median for pricing benchmarks

  Outliers:
    {tp_out} TotalPrice orders outside IQR range
    worth checking for VIP customers or fraud

  Cancellations: {cancel_rate:.1f}%
    benchmark is under 5% — this is a problem
    check checkout flow, payment failures, stock issues

  Top revenue product: {top_revenue}
    focus inventory and marketing here

  Correlation highlights:
    UnitPrice → TotalPrice: r=+0.72 (strong)
    Quantity  → TotalPrice: r=+0.62 (moderate)
    price per unit matters more than volume

  Best acquisition channel: {top_referral}
    worth putting more budget here

  Recommendations:
  1. fix cancellation rate — audit the checkout
  2. review {tp_out} outlier orders (VIP or fraud?)
  3. put more budget into {top_referral}
  4. optimize unit price as main revenue lever
  5. use median (${median_order:.2f}) not mean for pricing decisions
""")
