import matplotlib.pyplot as plt
import numpy as np

# 全局字体设置
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# -----------------------------
# 第一组数据
# -----------------------------
intervals_1 = ['<5%', '5-10%', '10-15%', '15-20%', '20-25%', '25-30%', '>30%']
counts_1 = [48140, 10402, 10506, 9340, 8938, 8547, 49211]
pcts_1 = [33.18, 7.17, 7.24, 6.44, 6.16, 5.89, 33.92]

# 颜色：突出两端
colors_1 = ['#1f77b4'] + ['#aec7e8'] * 5 + ['#ff7f0e']

fig1, ax1 = plt.subplots(figsize=(10, 6))
bars1 = ax1.bar(intervals_1, counts_1, color=colors_1)

for bar, cnt, pct in zip(bars1, counts_1, pcts_1):
    ax1.annotate(f'{cnt:,}\n({pct:.2f}%)',
                 xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                 xytext=(0, 3), textcoords="offset points",
                 ha='center', va='bottom', fontsize=9)

ax1.set_title('Bar Chart of Interval Distribution', fontsize=14,fontweight='bold')
ax1.set_xlabel('Interval Range', fontsize=12)
ax1.set_ylabel('Count', fontsize=12)
ax1.set_ylim(0, max(counts_1) * 1.15)
plt.xticks(rotation=15)
plt.tight_layout()

plt.savefig('interval_distribution_bar_chart_dataset1.png', dpi=300, bbox_inches='tight')
plt.close(fig1)

# -----------------------------
# 第二组数据
# -----------------------------
intervals_2 = ['<5%', '5-10%', '10-15%', '15-20%', '20-25%', '25-30%', '>30%']
counts_2 = [146686, 306, 114, 18, 12, 4, 0]
pcts_2 = [99.69, 0.21, 0.08, 0.01, 0.01, 0.0, 0.0]

# 颜色：<5% 突出，其余灰色；>30% 为0用浅灰
colors_2 = ['#1f77b4'] + list(plt.cm.Greys(np.linspace(0.6, 0.3, len(intervals_2)-2)))
colors_2.append('#dcdcdc')  # >30%

fig2, ax2 = plt.subplots(figsize=(10, 6))
bars2 = ax2.bar(intervals_2, counts_2, color=colors_2)

for bar, cnt, pct in zip(bars2, counts_2, pcts_2):
    if cnt > 0:
        label = f'{cnt:,}\n({pct:.2f}%)'
    else:
        label = '0\n(0.00%)'
    ax2.annotate(label,
                 xy=(bar.get_x() + bar.get_width()/2, bar.get_height()),
                 xytext=(0, 3), textcoords="offset points",
                 ha='center', va='bottom', fontsize=9)

ax2.set_title('Bar Chart of Interval Distribution', fontsize=14)
ax2.set_xlabel('Interval Range', fontsize=12)
ax2.set_ylabel('Count', fontsize=12)
ax2.set_ylim(0, max(counts_2) * 1.1)
plt.xticks(rotation=15)
plt.tight_layout()

plt.savefig('interval_distribution_bar_chart_dataset2.png', dpi=300, bbox_inches='tight')
plt.close(fig2)