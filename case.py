import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.manifold import TSNE

# ----------  4(a)  双边公平跷跷板 ----------
sns.set_style("whitegrid")
fig, ax = plt.subplots(figsize=(3.2,2.4))

lambda_vals = np.linspace(0,1,51)
user_fair    = 1 - lambda_vals                # 越大越公平
item_fair    = lambda_vals                    # 越大越公平
ax.plot(lambda_vals, user_fair, label='User Fairness', lw=2.5)
ax.plot(lambda_vals, item_fair, label='Item Fairness',  lw=2.5)
ax.axvline(0.42, color='green', ls='--', lw=1.5)   # 最优 λ
ax.scatter(0.42, 0.58, color='green', zorder=5)
ax.text(0.42, 0.58+0.05, 'λ*', color='green', ha='center', fontsize=10)
ax.set_xlabel(r'λ (trade-off weight)')
ax.set_ylabel('Normalized Fairness Score')
ax.set_ylim(0,1.05)
ax.legend(frameon=False)
plt.tight_layout()
plt.savefig('fig4_a.pdf')
plt.show()


# ----------  4(b)  t-SNE 噪声过滤前后 ----------
np.random.seed(42)
# 构造 3C 与母婴簇
n = 100
cluster_3c   = np.random.multivariate_normal([2,2], [[0.2,0],[0,0.2]], n)
cluster_baby = np.random.multivariate_normal([-2,-2], [[0.2,0],[0,0.2]], n)
alice_clean = np.array([[1.9,2.1]])
alice_noisy = np.array([[0.5,-0.5]])

# t-SNE 只是为了可视化，这里直接给出降维结果
emb = np.vstack([cluster_3c, cluster_baby, alice_clean, alice_noisy])
tsne = TSNE(n_components=2, random_state=42, perplexity=30)
emb_2d = tsne.fit_transform(emb)

fig, ax = plt.subplots(figsize=(3.2,2.6))
ax.scatter(emb_2d[:n,0], emb_2d[:n,1],  s=20, alpha=.7, label='3C cluster')
ax.scatter(emb_2d[n:2*n,0], emb_2d[n:2*n,1], s=20, alpha=.7, label='Baby cluster')
ax.scatter(emb_2d[-2,0], emb_2d[-2,1], c='green', marker='^', s=80, label='Alice (after)')
ax.scatter(emb_2d[-1,0], emb_2d[-1,1], c='red',   marker='x', s=80, label='Alice (before)')
ax.axis('off')
ax.legend(frameon=False, loc='upper left', fontsize=8)
plt.tight_layout()
plt.savefig('fig4_b.pdf')
plt.show()