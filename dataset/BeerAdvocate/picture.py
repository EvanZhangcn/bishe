import seaborn as sns
import matplotlib.pyplot as plt

# 数据
labels = ['Total\nInteractions', 'Top-20 Brand\nInteractions']
values = [1788, 27]

# 设置全局风格
sns.set_theme(style="whitegrid", font="Helvetica")
plt.rcParams["figure.dpi"] = 300  # 高分辨率

fig, ax = plt.subplots(figsize=(3.3, 4.5))  # 瘦高画布，适合单柱对比
palette = ["#4c72b0", "#dd8452"]

bars = ax.bar(labels, values, color=palette, width=0.45, edgecolor='white', linewidth=0.8)

# 数值标签
for bar in bars:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, height + 30,
            f'{int(height)}', ha='center', va='bottom',
            fontsize=11, weight='semibold')

# 轴标签与标题
ax.set_title('User 0 – Interaction Counts', pad=20, fontsize=13, weight='bold')
ax.set_ylabel('Number of Interactions', labelpad=10, fontsize=11)
ax.set_ylim(0, 1900)
sns.despine(left=True, bottom=True)  # 去掉多余边框
plt.tight_layout()

# 保存为高清 PDF
plt.savefig('user0_interactions.pdf', format='pdf', bbox_inches='tight')
plt.show()


import matplotlib.pyplot as plt

# 数据
sizes = [1788 - 27, 27]          # [非 Top-20, Top-20]
labels = ['Other Brands', 'Top-20 Brands']
colors = ['#4c72b0', '#dd8452']
explode = (0.05, 0.15)         # 让 Top-20 扇区稍微突出

plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['figure.dpi'] = 300
plt.rcParams['font.family'] = 'Helvetica'

fig, ax = plt.subplots(figsize=(4.5, 4.5))
wedges, texts, autotexts = ax.pie(
    sizes,
    labels=labels,
    colors=colors,
    autopct='%1.1f%%',
    startangle=90,
    pctdistance=0.75,
    explode=explode,
    shadow=True,
    textprops={'fontsize': 11, 'weight': 'semibold'}
)

# 美化百分比文字
for autotext in autotexts:
    autotext.set_color('white')
    autotext.set_fontsize(12)

ax.set_title('User 0 – Brand Interaction Share', fontsize=13, weight='bold', pad=20)
plt.tight_layout()
plt.savefig('user0_brand_pie.pdf', format='pdf', bbox_inches='tight')
plt.show()