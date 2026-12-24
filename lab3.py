# ======================================================================
# Задание 1. Знакомство с данными
# ======================================================================
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from sklearn.base import clone
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay

plt.rcParams.update({"figure.figsize": (7, 4.5), "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False})
COLORS = ["#B6653D", "#203F5B"]          # 0 — malignant, 1 — benign
CMAP = ListedColormap(COLORS)
RS = 42

data = load_breast_cancer(as_frame=True)
X, y = data.data, data.target
feature_names = list(X.columns)
class_names = list(data.target_names)

print("Размер X:", X.shape, " размер y:", y.shape)
print("Классы:", dict(enumerate(class_names)))
print("Признаки:", feature_names)
print("\nКоличество объектов по классам:")
print(y.value_counts().sort_index().rename(index=dict(enumerate(class_names))))
print("\nПропусков в данных:", int(X.isna().sum().sum()))
print("\nОсновные статистики (первые 10 признаков — средние значения 'mean ...'):")
print(X.describe().T.iloc[:10].round(3).to_string())

FEATS2 = ["worst radius", "worst concave points"]
fig, ax = plt.subplots()
for k in (0, 1):
    ax.scatter(X.loc[y == k, FEATS2[0]], X.loc[y == k, FEATS2[1]], s=15, alpha=0.7,
               color=COLORS[k], label=class_names[k])
ax.set_xlabel(FEATS2[0])
ax.set_ylabel(FEATS2[1])
ax.set_title("Breast cancer: два выбранных признака")
ax.legend()
plt.tight_layout()
plt.show()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=RS, stratify=y)
print("Train:", X_train.shape, " Test:", X_test.shape)
print(pd.DataFrame({"весь набор": y.value_counts(normalize=True),
                    "train": y_train.value_counts(normalize=True),
                    "test": y_test.value_counts(normalize=True)})
      .rename(index=dict(enumerate(class_names))).round(3))

np.savez("breast_cancer_split.npz",
         X_train=X_train.values, X_test=X_test.values,
         y_train=y_train.values, y_test=y_test.values,
         train_index=X_train.index.values, test_index=X_test.index.values,
         feature_names=np.array(feature_names))
print("Разбиение сохранено в breast_cancer_split.npz")

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RS)   # общая схема кросс-валидации


# ======================================================================
# Задание 2. Неоднородность и первое разбиение
# ======================================================================
def gini(labels):
    labels = np.asarray(labels)
    if labels.size == 0:
        return 0.0
    _, counts = np.unique(labels, return_counts=True)
    p = counts / counts.sum()
    return 1.0 - np.sum(p ** 2)


def entropy(labels):
    labels = np.asarray(labels)
    if labels.size == 0:
        return 0.0
    _, counts = np.unique(labels, return_counts=True)
    p = counts / counts.sum()
    return float(-np.sum(p * np.log2(p))) + 0.0     # + 0.0 убирает «-0.0»


print("Однородный узел [1,1,1,1]:  Gini =", gini([1, 1, 1, 1]), " H =", entropy([1, 1, 1, 1]))
print("Равные классы [0,0,1,1]:    Gini =", gini([0, 0, 1, 1]), " H =", entropy([0, 0, 1, 1]))
print("Корень (весь train):         Gini =", round(gini(y_train), 4), " H =", round(entropy(y_train), 4))


def gini_gain(x, labels, threshold):
    left, right = labels[x <= threshold], labels[x > threshold]
    n = len(labels)
    return gini(labels) - len(left) / n * gini(left) - len(right) / n * gini(right)


def scan_thresholds(feature):
    x = X_train[feature].values
    yy = y_train.values
    values = np.unique(x)
    thresholds = (values[:-1] + values[1:]) / 2          # середины между соседними значениями
    gains = np.array([gini_gain(x, yy, t) for t in thresholds])
    return thresholds, gains


fig, axes = plt.subplots(1, 2, figsize=(13, 4))
for ax, feature in zip(axes, FEATS2):
    thr, gains = scan_thresholds(feature)
    best = np.argmax(gains)
    print(f"\n{feature}: допустимых порогов {len(thr)}")
    sample = np.linspace(0, len(thr) - 1, 6).astype(int)
    print(pd.DataFrame({"порог": thr[sample], "ΔG": gains[sample]}).round(4).to_string(index=False))
    print(f"Лучший порог {thr[best]:.4f}, ΔG = {gains[best]:.4f}")
    stump = DecisionTreeClassifier(max_depth=1, random_state=RS).fit(X_train[[feature]], y_train)
    print(f"Порог корня sklearn-дерева по этому признаку: {stump.tree_.threshold[0]:.4f}")
    ax.plot(thr, gains, color=COLORS[1])
    ax.axvline(thr[best], color=COLORS[0], ls="--", label=f"лучший порог {thr[best]:.3f}")
    ax.set_xlabel(f"порог по признаку «{feature}»")
    ax.set_ylabel("выигрыш ΔG")
    ax.set_title(f"Выигрыш Джини: {feature}")
    ax.legend()
plt.tight_layout()
plt.show()


# ======================================================================
# Задание 3. Дерево решений
# ======================================================================
depths = list(range(1, 11)) + [None]
rows, trees_by_depth = [], {}
for d in depths:
    tree = DecisionTreeClassifier(max_depth=d, random_state=RS).fit(X_train, y_train)
    trees_by_depth[d] = tree
    scores = cross_val_score(DecisionTreeClassifier(max_depth=d, random_state=RS), X_train, y_train, cv=cv)
    rows.append({"max_depth": "None" if d is None else d,
                 "фактическая глубина": tree.get_depth(),
                 "листьев": tree.get_n_leaves(),
                 "accuracy train": accuracy_score(y_train, tree.predict(X_train)),
                 "CV accuracy": scores.mean(), "CV std": scores.std()})
depth_table = pd.DataFrame(rows)
print(depth_table.round(4).to_string(index=False))

best_depth = depths[int(depth_table["CV accuracy"].values.argmax())]
print("\nЛучшая глубина по кросс-валидации:", best_depth)

labels = depth_table["max_depth"].astype(str)
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
axes[0].plot(labels, depth_table["accuracy train"], "o-", color=COLORS[1], label="train")
axes[0].errorbar(labels, depth_table["CV accuracy"], yerr=depth_table["CV std"], fmt="s--",
                 color=COLORS[0], capsize=3, label="CV (5 фолдов)")
axes[0].set_xlabel("max_depth")
axes[0].set_ylabel("accuracy")
axes[0].set_title("Качество дерева в зависимости от глубины")
axes[0].legend()
axes[1].bar(labels, depth_table["листьев"], color=COLORS[1])
axes[1].set_xlabel("max_depth")
axes[1].set_ylabel("число листьев")
axes[1].set_title("Сложность дерева")
plt.tight_layout()
plt.show()

tree_best = trees_by_depth[best_depth]
# dpi=72: в sklearn 1.0 plot_tree рассчитывает позиции узлов в «точках» (1/72 дюйма),
# и при другом dpi рисунок съезжает за край
fig, ax = plt.subplots(figsize=(18, 8), dpi=72)
plot_tree(tree_best, max_depth=2, feature_names=feature_names, class_names=class_names,
          filled=True, rounded=True, ax=ax)
fig.suptitle(f"Верхние три уровня дерева (max_depth={best_depth})")
plt.show()

imp = pd.Series(tree_best.feature_importances_, index=feature_names).sort_values(ascending=False)
print("Три самых важных признака дерева:")
print(imp.head(3).round(4).to_string())

# Путь одного тестового объекта от корня до листа
obj = X_test.iloc[[0]]
node_path = tree_best.decision_path(obj).indices
t = tree_best.tree_
print(f"\nТестовый объект {obj.index[0]}, истинный класс: {class_names[y_test.iloc[0]]}")
for node in node_path:
    if t.children_left[node] == -1:
        counts = t.value[node][0]
        print(f"  Лист {node}: распределение train-объектов в листе {counts.astype(int)} "
              f"→ прогноз {class_names[int(np.argmax(counts))]}")
    else:
        f, thr = feature_names[t.feature[node]], t.threshold[node]
        val = obj.iloc[0][f]
        side = "≤" if val <= thr else ">"
        print(f"  Узел {node}: {f} = {val:.4f} {side} {thr:.4f} → "
              f"{'влево' if val <= thr else 'вправо'}")
print("predict_proba:", tree_best.predict_proba(obj).round(3))


# ======================================================================
# Задание 4. Ограничение сложности дерева
# ======================================================================
leaf_sizes = [1, 2, 5, 10, 20, 40, 80]
rows, trees_by_leaf = [], {}
for m in leaf_sizes:
    tree = DecisionTreeClassifier(min_samples_leaf=m, random_state=RS).fit(X_train, y_train)
    trees_by_leaf[m] = tree
    scores = cross_val_score(DecisionTreeClassifier(min_samples_leaf=m, random_state=RS), X_train, y_train, cv=cv)
    rows.append({"min_samples_leaf": m, "глубина": tree.get_depth(), "листьев": tree.get_n_leaves(),
                 "accuracy train": accuracy_score(y_train, tree.predict(X_train)),
                 "CV accuracy": scores.mean(), "CV std": scores.std()})
leaf_table = pd.DataFrame(rows)
print(leaf_table.round(4).to_string(index=False))
best_leaf = leaf_sizes[int(leaf_table["CV accuracy"].values.argmax())]
print("Лучший min_samples_leaf по CV:", best_leaf)

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
axes[0].plot(leaf_sizes, leaf_table["accuracy train"], "o-", color=COLORS[1], label="train")
axes[0].errorbar(leaf_sizes, leaf_table["CV accuracy"], yerr=leaf_table["CV std"], fmt="s--",
                 color=COLORS[0], capsize=3, label="CV")
axes[0].set_xlabel("count")
axes[0].set_xlabel("min_samples_leaf (лог. шкала)")
axes[0].set_ylabel("accuracy")
axes[0].set_title("Качество и минимальный размер листа")
axes[0].legend()
axes[1].plot(leaf_sizes, leaf_table["листьев"], "o-", color=COLORS[1], label="листьев")
axes[1].plot(leaf_sizes, leaf_table["глубина"], "s--", color=COLORS[0], label="глубина")
axes[1].set_xscale("log")
axes[1].set_xlabel("min_samples_leaf (лог. шкала)")
axes[1].set_title("Сложность дерева")
axes[1].legend()
plt.tight_layout()
plt.show()


def leaf_size_stats(tree):
    t = tree.tree_
    leaves = t.children_left == -1
    sizes = t.n_node_samples[leaves]
    return sizes.min(), np.median(sizes), sizes.max()


cmp_rows = []
for name, tree in [(f"max_depth={best_depth}", trees_by_depth[best_depth]),
                   (f"min_samples_leaf={best_leaf}", trees_by_leaf[best_leaf]),
                   ("без ограничений", trees_by_depth[None])]:
    mn, med, mx = leaf_size_stats(tree)
    cmp_rows.append({"дерево": name, "глубина": tree.get_depth(), "листьев": tree.get_n_leaves(),
                     "мин. лист": mn, "медиана листа": med, "макс. лист": mx,
                     "accuracy train": accuracy_score(y_train, tree.predict(X_train))})
print("\nСравнение ограничений на конкретных деревьях:")
print(pd.DataFrame(cmp_rows).round(4).to_string(index=False))


# ======================================================================
# Задание 5. Случайный лес
# ======================================================================
tree_cv = cross_val_score(DecisionTreeClassifier(random_state=RS), X_train, y_train, cv=cv)
rf_cv = cross_val_score(RandomForestClassifier(random_state=RS), X_train, y_train, cv=cv)
print(f"Дерево (без ограничений): CV = {tree_cv.mean():.4f} ± {tree_cv.std():.4f}")
print(f"Случайный лес (100 деревьев): CV = {rf_cv.mean():.4f} ± {rf_cv.std():.4f}")

n_list = [5, 10, 25, 50, 100]
rows = []
for mf in ["sqrt", "log2", None]:
    for n in n_list:
        model = RandomForestClassifier(n_estimators=n, max_features=mf, random_state=RS)
        t0 = time.perf_counter()
        model.fit(X_train, y_train)
        fit_time = time.perf_counter() - t0
        scores = cross_val_score(clone(model), X_train, y_train, cv=cv)
        rows.append({"max_features": str(mf), "n_estimators": n, "время fit, с": fit_time,
                     "CV accuracy": scores.mean(), "CV std": scores.std()})
rf_table = pd.DataFrame(rows)
print(rf_table.round(4).to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
for (mf, part), color in zip(rf_table.groupby("max_features", sort=False), ["#203F5B", "#B6653D", "#5E8C61"]):
    axes[0].plot(part["n_estimators"], part["время fit, с"], "o-", color=color, label=f"max_features={mf}")
    axes[1].plot(part["n_estimators"], part["CV accuracy"], "o-", color=color, label=f"max_features={mf}")
axes[1].axhline(tree_cv.mean(), color="gray", ls=":", label="одиночное дерево")
axes[0].set_xlabel("n_estimators")
axes[0].set_ylabel("время обучения, с")
axes[0].set_title("Время обучения леса")
axes[1].set_xlabel("n_estimators")
axes[1].set_ylabel("CV accuracy")
axes[1].set_title("Качество леса (5-fold CV)")
for ax in axes:
    ax.legend(fontsize=8)
plt.tight_layout()
plt.show()

rf = RandomForestClassifier(n_estimators=100, random_state=RS).fit(X_train, y_train)
rf_imp = pd.Series(rf.feature_importances_, index=feature_names).sort_values(ascending=False)
print("Пять важнейших признаков леса:")
print(rf_imp.head(5).round(4).to_string())
print("\nПять важнейших признаков одиночного дерева:")
print(imp.head(5).round(4).to_string())
print("\nПризнаков с ненулевой важностью: дерево —", int((imp > 0).sum()), ", лес —", int((rf_imp > 0).sum()))


# ======================================================================
# Задание 6. Метод k ближайших соседей
# ======================================================================
ks = list(range(1, 26, 2))
rows = []
for k in ks:
    # .values: в sklearn 1.0 kNN, обученный на DataFrame, выдаёт ложное предупреждение об именах признаков
    raw = cross_val_score(KNeighborsClassifier(n_neighbors=k), X_train.values, y_train, cv=cv)
    std = cross_val_score(make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k)),
                          X_train, y_train, cv=cv)
    rows.append({"k": k, "CV исходные": raw.mean(), "CV стандартиз.": std.mean()})
knn_table = pd.DataFrame(rows)
print(knn_table.round(4).to_string(index=False))

fig, ax = plt.subplots()
ax.plot(knn_table["k"], knn_table["CV исходные"], "o-", color=COLORS[0], label="исходные признаки")
ax.plot(knn_table["k"], knn_table["CV стандартиз."], "s-", color=COLORS[1], label="StandardScaler")
ax.set_xlabel("k (число соседей)")
ax.set_ylabel("CV accuracy")
ax.set_title("kNN: влияние k и масштабирования")
ax.legend()
plt.tight_layout()
plt.show()

rows = []
for p in (1, 2):
    for w in ("uniform", "distance"):
        for k in ks:
            pipe = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k, p=p, weights=w))
            rows.append({"p": p, "weights": w, "k": k, "CV": cross_val_score(pipe, X_train, y_train, cv=cv).mean()})
knn_grid = pd.DataFrame(rows)
best_cfg = knn_grid.loc[knn_grid.groupby(["p", "weights"])["CV"].idxmax()]
print("\nЛучшее k для каждой комбинации (стандартизованные признаки):")
print(best_cfg.round(4).to_string(index=False))

fig, ax = plt.subplots()
for (p, w), part in knn_grid.groupby(["p", "weights"]):
    ax.plot(part["k"], part["CV"], "o-" if w == "uniform" else "s--", label=f"p={p}, {w}")
ax.set_xlabel("k")
ax.set_ylabel("CV accuracy")
ax.set_title("kNN (StandardScaler): метрика и веса")
ax.legend()
plt.tight_layout()
plt.show()

# Пять ближайших соседей одного тестового объекта (евклидово расстояние в стандартизованном пространстве)
knn5 = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5, p=2)).fit(X_train, y_train)
scaler_knn = knn5.named_steps["standardscaler"]
query = scaler_knn.transform(X_test.iloc[[0]])
dist, ind = knn5.named_steps["kneighborsclassifier"].kneighbors(query)
neighbors = pd.DataFrame({"индекс в X": X_train.index[ind[0]],
                          "класс": [class_names[c] for c in y_train.values[ind[0]]],
                          "расстояние": dist[0]})
print(f"\nТестовый объект {X_test.index[0]} (истинный класс {class_names[y_test.iloc[0]]}),"
      f" прогноз kNN: {class_names[knn5.predict(X_test.iloc[[0]])[0]]}")
print(neighbors.round(4).to_string(index=False))

nearest = scaler_knn.transform(X_train.iloc[[ind[0][0]]])
manual = np.sqrt(np.sum((query - nearest) ** 2))
print(f"Проверка вручную: sqrt(sum((x - x_1)^2)) = {manual:.4f}; kneighbors дал {dist[0][0]:.4f}")


# ======================================================================
# Задание 7. Сравнение методов
# ======================================================================
def timed_fit(estimator):
    est = clone(estimator)
    t0 = time.perf_counter()
    est.fit(X_train, y_train)
    return est, time.perf_counter() - t0


searches = {
    "Дерево решений": GridSearchCV(
        DecisionTreeClassifier(random_state=RS),
        {"max_depth": [None, 2, 3, 4, 5, 6, 8], "min_samples_leaf": [1, 2, 5, 10, 20]}, cv=cv),
    "Случайный лес": GridSearchCV(
        RandomForestClassifier(random_state=RS),
        {"n_estimators": [50, 100], "max_features": ["sqrt", "log2", None]}, cv=cv),
    "kNN": GridSearchCV(
        make_pipeline(StandardScaler(), KNeighborsClassifier()),
        {"kneighborsclassifier__n_neighbors": ks, "kneighborsclassifier__p": [1, 2],
         "kneighborsclassifier__weights": ["uniform", "distance"]}, cv=cv),
    "Логистическая регрессия": GridSearchCV(
        make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
        {"logisticregression__C": [0.01, 0.1, 1, 10, 100]}, cv=cv),
    "SVM (RBF)": GridSearchCV(
        make_pipeline(StandardScaler(), SVC()),
        {"svc__C": [0.1, 1, 10, 100], "svc__gamma": ["scale", 0.001, 0.01, 0.1]}, cv=cv),
}

final, rows, preds = {}, [], {}
for name, search in searches.items():
    search.fit(X_train, y_train)                         # подбор только на train
    model, fit_time = timed_fit(search.best_estimator_)  # время обучения итоговой модели
    t0 = time.perf_counter()
    pred = model.predict(X_test)
    pred_time = time.perf_counter() - t0
    final[name], preds[name] = model, pred
    params = {k.split("__")[-1]: v for k, v in search.best_params_.items()}
    rows.append({"Модель": name, "лучшие параметры (CV)": params,
                 "CV accuracy": search.best_score_,
                 "Accuracy train": accuracy_score(y_train, model.predict(X_train)),
                 "Accuracy test": accuracy_score(y_test, pred),
                 "Ошибок": int((pred != y_test.values).sum()),
                 "Время fit, с": fit_time, "Время predict, с": pred_time})
results = pd.DataFrame(rows)
pd.set_option("display.max_colwidth", 80)
print(results.drop(columns="лучшие параметры (CV)").round(4).to_string(index=False))
print()
for _, r in results.iterrows():
    print(f"{r['Модель']:25s} {r['лучшие параметры (CV)']}")

fig, axes = plt.subplots(1, 5, figsize=(20, 3.8))
for ax, (name, pred) in zip(axes, preds.items()):
    ConfusionMatrixDisplay(confusion_matrix(y_test, pred), display_labels=class_names).plot(
        ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(name, fontsize=10)
plt.tight_layout()
plt.show()

pred_df = pd.DataFrame(preds, index=X_test.index)
pred_df.insert(0, "истина", y_test.values)
disagree = pred_df[pred_df.drop(columns="истина").nunique(axis=1) > 1]
print(f"Тестовых объектов, на которых модели расходятся: {len(disagree)} из {len(pred_df)}")
print(disagree.replace({0: "malignant", 1: "benign"}).to_string())
all_wrong = pred_df[(pred_df.drop(columns="истина").ne(pred_df["истина"], axis=0)).all(axis=1)]
print("\nОбъектов, на которых ошибаются все модели:", len(all_wrong), list(all_wrong.index))

# Отдельные двумерные модели — только для визуализации границ
X2_train = X_train[FEATS2].values
best_tree_params = searches["Дерево решений"].best_params_
models2d = {
    "Дерево решений": DecisionTreeClassifier(random_state=RS, **best_tree_params),
    "Случайный лес": RandomForestClassifier(random_state=RS),
    "kNN (k=15, станд.)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=15)),
}
xx, yy = np.meshgrid(np.linspace(X2_train[:, 0].min() - 1, X2_train[:, 0].max() + 1, 300),
                     np.linspace(X2_train[:, 1].min() - .02, X2_train[:, 1].max() + .02, 300))
fig, axes = plt.subplots(1, 3, figsize=(17, 4.5), sharey=True)
for ax, (name, model) in zip(axes, models2d.items()):
    model.fit(X2_train, y_train)
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    ax.contourf(xx, yy, Z, levels=[-0.5, 0.5, 1.5], cmap=CMAP, alpha=0.2)
    for k in (0, 1):
        ax.scatter(X2_train[y_train == k, 0], X2_train[y_train == k, 1], s=12, color=COLORS[k],
                   label=class_names[k])
    ax.set_title(f"{name} (2 признака, train)")
    ax.set_xlabel(FEATS2[0])
axes[0].set_ylabel(FEATS2[1])
axes[0].legend()
plt.tight_layout()
plt.show()


# ======================================================================
# Задание 8. Дополнительное исследование (по выбору)
# ======================================================================
noise_levels = [0, 5, 10, 30, 100]
rng = np.random.default_rng(RS)
noise_all = rng.normal(size=(len(X_train), max(noise_levels)))     # воспроизводимый шум

noise_models = {
    "Дерево (настроенное)": final["Дерево решений"],
    "Случайный лес (настроенный)": final["Случайный лес"],
    "kNN (станд., настроенный)": final["kNN"],
}
rows = []
for n_noise in noise_levels:
    Xn = np.hstack([X_train.values, noise_all[:, :n_noise]])
    row = {"шумовых признаков": n_noise}
    for name, model in noise_models.items():
        row[name] = cross_val_score(clone(model), Xn, y_train, cv=cv).mean()
    rows.append(row)
noise_table = pd.DataFrame(rows)
print(noise_table.round(4).to_string(index=False))

fig, ax = plt.subplots()
for name, color in zip(noise_models, ["#B6653D", "#203F5B", "#5E8C61"]):
    ax.plot(noise_table["шумовых признаков"], noise_table[name], "o-", color=color, label=name)
ax.set_xlabel("число добавленных шумовых признаков")
ax.set_ylabel("CV accuracy (train)")
ax.set_title("Вариант А: устойчивость к шумовым признакам")
ax.legend()
plt.tight_layout()
plt.show()

# Как шум меняет соотношение «ближний / дальний сосед» для kNN
for n_noise in [0, 30, 100]:
    Xn = StandardScaler().fit_transform(np.hstack([X_train.values, noise_all[:, :n_noise]]))
    d = np.sqrt(((Xn[:1] - Xn[1:]) ** 2).sum(axis=1))
    print(f"шум={n_noise:3d}: расстояние до ближайшего / до самого дальнего объекта = {d.min() / d.max():.3f}")
