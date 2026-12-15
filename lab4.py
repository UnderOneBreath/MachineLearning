# ======================================================================
# 0. Загрузка и исследование данных
# ======================================================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.manifold import TSNE
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss

digits = load_digits()
X = pd.DataFrame(digits.data, columns=[f"pixel_{i}" for i in range(digits.data.shape[1])])
y = pd.Series(digits.target, name="digit")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=7
)

scaler = StandardScaler()
X_train_std = scaler.fit_transform(X_train)
X_test_std = scaler.transform(X_test)

print("Размер данных:", X.shape)
print("Число классов:", y.nunique())
print("Train:", X_train.shape, "Test:", X_test.shape)
print("\nДоли классов в train:")
print(y_train.value_counts(normalize=True).sort_index())


# ======================================================================
# Задание 0
# ======================================================================
import time


def scatter_digits(ax, Z, labels, title):
    """Точки 2D-проекции, раскрашенные по цифрам, с подписью цифры в центре группы."""
    labels = np.asarray(labels)
    sc = ax.scatter(Z[:, 0], Z[:, 1], c=labels, cmap="tab10", s=8, alpha=0.75, vmin=-0.5, vmax=9.5)
    for d in range(10):
        cx, cy = np.median(Z[labels == d], axis=0)
        ax.text(cx, cy, str(d), fontsize=13, weight="bold", ha="center", va="center",
                bbox=dict(boxstyle="circle,pad=0.2", fc="white", ec="0.5", alpha=0.85))
    ax.set_title(title)
    return sc


fig, axes = plt.subplots(3, 5, figsize=(9, 6))
for ax, idx in zip(axes.ravel(), X_train.index[:15]):
    ax.imshow(digits.images[idx], cmap="gray_r")
    ax.set_title(f"цифра {digits.target[idx]}")
    ax.axis("off")
fig.suptitle("Примеры изображений из обучающей выборки (8×8 пикселей)")
plt.tight_layout()
plt.show()

counts = pd.DataFrame({"train": y_train.value_counts().sort_index(),
                       "test": y_test.value_counts().sort_index()})
counts["доля train"] = (counts["train"] / counts["train"].sum()).round(3)
counts["доля test"] = (counts["test"] / counts["test"].sum()).round(3)
print(counts.to_string())
print("\nДиапазон яркости пикселей:", X.values.min(), "…", X.values.max())
print("Пикселей с нулевым разбросом на train:", int((X_train.std() == 0).sum()))


# ======================================================================
# 1. PCA — главные компоненты
# ======================================================================
pca_full = PCA(random_state=7).fit(X_train_std)
cum = np.cumsum(pca_full.explained_variance_ratio_)
n80 = int(np.argmax(cum >= 0.80) + 1)
print("Доля дисперсии 1-й и 2-й компонент:", pca_full.explained_variance_ratio_[:2].round(4))
print("Суммарно у первых двух компонент:", round(cum[1], 4))
print("Минимальное число компонент для ≥80% дисперсии:", n80, f"(накоплено {cum[n80 - 1]:.4f})")
for k in (5, 10, 20, 30, 40):
    print(f"  {k:2d} компонент → {cum[k - 1]:.3f}")

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(np.arange(1, len(cum) + 1), cum, marker=".", color="#203F5B")
ax.axhline(0.80, color="#B6653D", ls="--", label="80 % дисперсии")
ax.axvline(n80, color="gray", ls=":", label=f"{n80} компонент")
ax.set_xlabel("число главных компонент")
ax.set_ylabel("накопленная доля дисперсии")
ax.set_title("PCA на стандартизованных Digits (train)")
ax.legend()
plt.tight_layout()
plt.show()

pca2 = PCA(n_components=2, random_state=7).fit(X_train_std)
Z_train_pca = pca2.transform(X_train_std)
Z_test_pca = pca2.transform(X_test_std)          # тот же обученный PCA, без повторного fit

fig, ax = plt.subplots(figsize=(7, 6))
sc = scatter_digits(ax, Z_train_pca, y_train, "PCA: первые две компоненты (train)")
ax.set_xlabel(f"PC1 ({pca2.explained_variance_ratio_[0]:.1%} дисперсии)")
ax.set_ylabel(f"PC2 ({pca2.explained_variance_ratio_[1]:.1%} дисперсии)")
plt.colorbar(sc, ax=ax, ticks=range(10), label="цифра")
plt.tight_layout()
plt.show()

pca80 = PCA(n_components=n80, random_state=7).fit(X_train_std)
print("Размеры: train", Z_train_pca.shape, " test", Z_test_pca.shape,
      f" | test в {n80} компонентах:", pca80.transform(X_test_std).shape)


# ======================================================================
# 2. LDA — линейный дискриминантный анализ
# ======================================================================
lda = LinearDiscriminantAnalysis(n_components=2).fit(X_train_std, y_train)
Z_train_lda = lda.transform(X_train_std)
Z_test_lda = lda.transform(X_test_std)
print("Размеры LDA-проекций: train", Z_train_lda.shape, " test", Z_test_lda.shape)
print("Доля межклассового разброса, объяснённая двумя дискриминантами:",
      lda.explained_variance_ratio_.round(4), "→ сумма", round(lda.explained_variance_ratio_.sum(), 4))

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
scatter_digits(axes[0], Z_train_pca, y_train, "PCA (без меток), train")
axes[0].set_xlabel("PC1")
axes[0].set_ylabel("PC2")
scatter_digits(axes[1], Z_train_lda, y_train, "LDA (с метками), train")
axes[1].set_xlabel("LD1")
axes[1].set_ylabel("LD2")
plt.tight_layout()
plt.show()


# ======================================================================
# 3. Классификация до и после понижения размерности
# ======================================================================
def evaluate_logreg(Ztr, Zte):
    model = LogisticRegression(max_iter=5000).fit(Ztr, y_train)
    return accuracy_score(y_test, model.predict(Zte)), log_loss(y_test, model.predict_proba(Zte))


reduction_rows = []
for name, Ztr, Zte in [("64 стандартизованных признака", X_train_std, X_test_std),
                       ("PCA, 2 компоненты", Z_train_pca, Z_test_pca),
                       ("LDA, 2 компоненты", Z_train_lda, Z_test_lda),
                       (f"PCA, {n80} компонент (80 % дисп.)", pca80.transform(X_train_std), pca80.transform(X_test_std)),
                       ("LDA, 9 компонент", *[LinearDiscriminantAnalysis(n_components=9).fit(X_train_std, y_train)
                                               .transform(Z) for Z in (X_train_std, X_test_std)])]:
    acc, ll = evaluate_logreg(Ztr, Zte)
    reduction_rows.append({"Признаки": name, "число признаков": Ztr.shape[1],
                           "accuracy test": acc, "log_loss test": ll})
reduction_table = pd.DataFrame(reduction_rows)
print(reduction_table.round(4).to_string(index=False))
print("\nПервые три строки — обязательные режимы задания, две последние — дополнительное сравнение.")


# ======================================================================
# 4. t-SNE — визуализация локальных соседств
# ======================================================================
import warnings
warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn.manifold")   # сообщение о смене init в sklearn 1.2

tsne_maps = {}
fig, axes = plt.subplots(1, 3, figsize=(19, 6))
for ax, perp in zip(axes, [5, 20, 40]):
    t0 = time.perf_counter()
    tsne = TSNE(n_components=2, perplexity=perp, init="pca", learning_rate=200.0, random_state=7)
    Z = tsne.fit_transform(X_train_std)
    tsne_maps[perp] = Z
    scatter_digits(ax, Z, y_train, f"t-SNE, perplexity={perp} ({time.perf_counter() - t0:.0f} с)")
    ax.set_xticks([])
    ax.set_yticks([])
plt.tight_layout()
plt.show()


# ======================================================================
# 4. t-SNE — визуализация локальных соседств
# ======================================================================
# Числовая проверка: насколько «чистые» соседства на карте —
# доля из 10 ближайших соседей на карте, у которых та же цифра.
from sklearn.neighbors import NearestNeighbors


def neighbor_purity(Z, labels, k=10):
    idx = NearestNeighbors(n_neighbors=k + 1).fit(Z).kneighbors(Z, return_distance=False)[:, 1:]
    labels = np.asarray(labels)
    return (labels[idx] == labels[:, None]).mean()


purity = {"исходные 64 станд.": neighbor_purity(X_train_std, y_train),
          "PCA 2D": neighbor_purity(Z_train_pca, y_train),
          "LDA 2D": neighbor_purity(Z_train_lda, y_train)}
purity.update({f"t-SNE, perplexity={p}": neighbor_purity(Z, y_train) for p, Z in tsne_maps.items()})
print(pd.Series(purity, name="доля соседей той же цифры").round(3).to_string())


# ======================================================================
# 6. Итоговое задание: UMAP — применение и анализ
# ======================================================================
# Если пакет не установлен, выполните в отдельной ячейке:
# %pip install umap-learn

import warnings
warnings.filterwarnings("ignore", message="IProgress not found")   # tqdm без ipywidgets

import umap

umap_settings = [
    {"n_neighbors": 15, "min_dist": 0.1},   # стартовые параметры задания
    {"n_neighbors": 5, "min_dist": 0.0},    # очень локальная структура, плотные «комки»
    {"n_neighbors": 50, "min_dist": 0.5},   # более глобальная структура, рыхлые группы
]

umap_rows = []
fig, axes = plt.subplots(1, 3, figsize=(19, 6))
for ax, params in zip(axes, umap_settings):
    t0 = time.perf_counter()
    reducer = umap.UMAP(n_components=2, random_state=7, n_jobs=1, **params).fit(X_train_std)   # fit только на train
    Z_tr = reducer.embedding_
    Z_te = reducer.transform(X_test_std)                                            # тот же reducer для test
    elapsed = time.perf_counter() - t0
    clf = LogisticRegression(max_iter=5000).fit(Z_tr, y_train)
    umap_rows.append({**params,
                      "accuracy test": accuracy_score(y_test, clf.predict(Z_te)),
                      "log_loss test": log_loss(y_test, clf.predict_proba(Z_te)),
                      "чистота соседей (train)": neighbor_purity(Z_tr, y_train),
                      "время, с": elapsed})
    scatter_digits(ax, Z_tr, y_train, f"UMAP: n_neighbors={params['n_neighbors']}, min_dist={params['min_dist']}")
    ax.set_xticks([])
    ax.set_yticks([])
plt.tight_layout()
plt.show()

umap_table = pd.DataFrame(umap_rows)
print(umap_table.round(4).to_string(index=False))

print("\nДля сравнения (логистическая регрессия на test):")
print(pd.concat([reduction_table.iloc[:3][["Признаки", "accuracy test", "log_loss test"]],
                 pd.DataFrame({"Признаки": [f"UMAP {r['n_neighbors']}/{r['min_dist']}" for r in umap_rows],
                               "accuracy test": umap_table["accuracy test"],
                               "log_loss test": umap_table["log_loss test"]})]).round(4).to_string(index=False))
