# ======================================================================
# 1. Изучение данных
# ======================================================================
import json
import os
import time

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, log_loss, confusion_matrix, ConfusionMatrixDisplay

plt.rcParams.update({"figure.figsize": (7, 5), "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False})
CLASS_COLORS = ["#203F5B", "#B6653D", "#5E8C61"]
CMAP = ListedColormap(CLASS_COLORS)
RANDOM_STATE = 7

wine = load_wine(as_frame=True)
X = wine.data
y = wine.target
feature_names = list(X.columns)
class_names = list(wine.target_names)

print("Количество объектов:", X.shape[0])
print("Количество признаков:", X.shape[1])
print("Признаки:", feature_names)
print("Классы:", class_names)
print("\nКоличество объектов каждого класса:")
print(y.value_counts().sort_index().rename(index=dict(enumerate(class_names))))
print("\nПропуски:", int(X.isna().sum().sum()))
print("\nОсновные статистики признаков:")
print(X.describe().T.round(3).to_string())

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=RANDOM_STATE)

print("\nTrain:", X_train.shape, "Test:", X_test.shape)
print("Классы в train:", np.bincount(y_train), " Классы в test:", np.bincount(y_test))


# ======================================================================
# 2. Подготовка трёх вариантов данных
# ======================================================================
scaler = StandardScaler().fit(X_train)          # параметры — только по train
X_train_std = pd.DataFrame(scaler.transform(X_train), columns=feature_names, index=X_train.index)
X_test_std = pd.DataFrame(scaler.transform(X_test), columns=feature_names, index=X_test.index)

TWO = ["alcohol", "color_intensity"]

representations = {
    "13 исходных": (X_train.values, X_test.values),
    "13 станд.": (X_train_std.values, X_test_std.values),
    "2 станд.": (X_train_std[TWO].values, X_test_std[TWO].values),
}
for name, (a, b) in representations.items():
    print(f"{name:12s} train {a.shape}  test {b.shape}")

scales = pd.DataFrame({
    "min": X_train.min(), "max": X_train.max(),
    "std": X_train.std(ddof=0),
    "std после станд.": X_train_std.std(ddof=0),
}).sort_values("std", ascending=False)
print("\nМасштабы признаков на обучении:")
print(scales.round(3).to_string())
print("\nОтношение наибольшего std к наименьшему:",
      round(scales["std"].max() / scales["std"].min(), 1))

fig, ax = plt.subplots(figsize=(9, 4))
ax.bar(scales.index, scales["std"], color=CLASS_COLORS[0])
ax.set_yscale("log")
ax.set_ylabel("Стандартное отклонение (лог. шкала)")
ax.set_title("Масштабы исходных признаков Wine (train)")
plt.xticks(rotation=60, ha="right")
plt.tight_layout()
plt.show()


# ======================================================================
# 3. Логистическая регрессия
# ======================================================================
def plot_boundary(ax, model, X2, y2, title, support=None, n=300):
    """Закрашивает области классов двумерной модели и наносит объекты."""
    x_min, x_max = X2[:, 0].min() - 0.7, X2[:, 0].max() + 0.7
    y_min, y_max = X2[:, 1].min() - 0.7, X2[:, 1].max() + 0.7
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, n), np.linspace(y_min, y_max, n))
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    ax.contourf(xx, yy, Z, levels=[-0.5, 0.5, 1.5, 2.5], cmap=CMAP, alpha=0.18)
    ax.contour(xx, yy, Z, levels=[0.5, 1.5], colors="k", linewidths=0.8)
    for k in range(3):
        ax.scatter(X2[y2 == k, 0], X2[y2 == k, 1], color=CLASS_COLORS[k],
                   edgecolor="white", s=30, label=class_names[k])
    if support is not None:
        ax.scatter(support[:, 0], support[:, 1], s=110, facecolors="none",
                   edgecolors="k", linewidths=1.1, label="опорные векторы")
    ax.set_xlabel("alcohol (станд.)")
    ax.set_ylabel("color_intensity (станд.)")
    ax.set_title(title)
    return xx, yy


logreg = {}
rows = []
for name, (Xtr, Xte) in representations.items():
    model = LogisticRegression(C=1, max_iter=20000).fit(Xtr, y_train)
    logreg[name] = model
    proba = model.predict_proba(Xtr)
    rows.append({"Представление": name,
                 "accuracy train": accuracy_score(y_train, model.predict(Xtr)),
                 "log-loss train": log_loss(y_train, proba),
                 "итераций": int(model.n_iter_[0]),
                 "норма коэф.": np.linalg.norm(model.coef_)})
lr_table = pd.DataFrame(rows)
print(lr_table.round(4).to_string(index=False))

Xtr2 = representations["2 станд."][0]
m2 = logreg["2 станд."]
print("\nПервые 5 обучающих объектов (2 станд. признака):")
demo = pd.DataFrame(Xtr2[:5], columns=TWO).round(3)
demo["y"] = y_train.values[:5]
demo["predict"] = m2.predict(Xtr2[:5])
demo[[f"P({c})" for c in class_names]] = m2.predict_proba(Xtr2[:5]).round(3)
demo[[f"df_{c}" for c in class_names]] = m2.decision_function(Xtr2[:5]).round(3)
print(demo.to_string(index=False))
print("Сумма вероятностей по строкам:", m2.predict_proba(Xtr2[:5]).sum(axis=1))

print("\nКоэффициенты (13 станд.), строки — классы:")
coef13 = pd.DataFrame(logreg["13 станд."].coef_, index=class_names, columns=feature_names)
print(coef13.round(3).T.to_string())
print("\nКоэффициенты (2 станд.):")
print(pd.DataFrame(m2.coef_, index=class_names, columns=TWO).assign(intercept=m2.intercept_).round(3).to_string())

fig, ax = plt.subplots()
plot_boundary(ax, m2, Xtr2, y_train.values, "Логистическая регрессия, C=1 (train)")
ax.legend(loc="upper left")
plt.tight_layout()
plt.show()


# ======================================================================
# 4. Влияние $C$ в логистической регрессии
# ======================================================================
C_values = [0.01, 0.1, 1, 10, 100]
Xtr13 = representations["13 станд."][0]

rows = []
for C in C_values:
    model = LogisticRegression(C=C, max_iter=20000).fit(Xtr13, y_train)
    rows.append({"C": C,
                 "accuracy train": accuracy_score(y_train, model.predict(Xtr13)),
                 "log-loss train": log_loss(y_train, model.predict_proba(Xtr13)),
                 "норма коэф.": np.linalg.norm(model.coef_)})
lr_C_table = pd.DataFrame(rows)
print(lr_C_table.round(4).to_string(index=False))

fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
for ax, col in zip(axes, ["accuracy train", "log-loss train", "норма коэф."]):
    ax.plot(lr_C_table["C"], lr_C_table[col], "o-", color=CLASS_COLORS[0])
    ax.set_xscale("log")
    ax.set_xlabel("C (лог. шкала)")
    ax.set_title(col)
axes[2].set_yscale("log")
fig.suptitle("Логистическая регрессия, 13 стандартизованных признаков")
plt.tight_layout()
plt.show()


# ======================================================================
# 5. Линейный SVM
# ======================================================================
svm_lin = {}
rows = []
for name, (Xtr, Xte) in representations.items():
    t0 = time.perf_counter()
    model = SVC(kernel="linear", C=1).fit(Xtr, y_train)
    svm_lin[name] = model
    rows.append({"Представление": name,
                 "accuracy train": accuracy_score(y_train, model.predict(Xtr)),
                 "опорных векторов": int(model.n_support_.sum()),
                 "по классам": model.n_support_.tolist(),
                 "время fit, с": time.perf_counter() - t0})
svm_table = pd.DataFrame(rows)
print(svm_table.round(4).to_string(index=False))

s2 = svm_lin["2 станд."]
print("\ndecision_function (ovr-форма) для первых 5 объектов, 2 станд. признака:")
print(pd.DataFrame(s2.decision_function(Xtr2[:5]), columns=class_names).round(3)
      .assign(predict=s2.predict(Xtr2[:5]), y=y_train.values[:5]).to_string(index=False))

fig, ax = plt.subplots()
plot_boundary(ax, s2, Xtr2, y_train.values, "Линейный SVM, C=1 (train)", support=s2.support_vectors_)
ax.legend(loc="upper left")
plt.tight_layout()
plt.show()

# SVC решает многоклассовую задачу схемой «один против одного»:
# для каждой пары классов строится своя полоса. Покажем зазор каждой пары.
fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
for ax, (a, b) in zip(axes, [(0, 1), (0, 2), (1, 2)]):
    mask = np.isin(y_train.values, [a, b])
    Xp, yp = Xtr2[mask], y_train.values[mask]
    pair = SVC(kernel="linear", C=1).fit(Xp, yp)
    xx, yy = np.meshgrid(np.linspace(Xtr2[:, 0].min() - .5, Xtr2[:, 0].max() + .5, 300),
                         np.linspace(Xtr2[:, 1].min() - .5, Xtr2[:, 1].max() + .5, 300))
    Z = pair.decision_function(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    ax.contourf(xx, yy, Z, levels=[-1, 1], colors=["#d9d9d9"], alpha=0.5)
    ax.contour(xx, yy, Z, levels=[-1, 0, 1], colors="k", linestyles=["--", "-", "--"], linewidths=1)
    for k in (a, b):
        ax.scatter(Xp[yp == k, 0], Xp[yp == k, 1], color=CLASS_COLORS[k], edgecolor="white", s=30,
                   label=class_names[k])
    ax.scatter(pair.support_vectors_[:, 0], pair.support_vectors_[:, 1], s=110, facecolors="none",
               edgecolors="k", label=f"опорные ({len(pair.support_)})")
    ax.set_title(f"Пара {class_names[a]} / {class_names[b]}: граница и зазор")
    ax.set_xlabel("alcohol (станд.)")
    ax.set_ylabel("color_intensity (станд.)")
    ax.legend(loc="upper left", fontsize=8)
plt.tight_layout()
plt.show()

# Сравнение с логистической регрессией на одном графике
xx, yy = np.meshgrid(np.linspace(Xtr2[:, 0].min() - .7, Xtr2[:, 0].max() + .7, 400),
                     np.linspace(Xtr2[:, 1].min() - .7, Xtr2[:, 1].max() + .7, 400))
grid = np.c_[xx.ravel(), yy.ravel()]
fig, ax = plt.subplots()
for k in range(3):
    ax.scatter(Xtr2[y_train.values == k, 0], Xtr2[y_train.values == k, 1], color=CLASS_COLORS[k],
               edgecolor="white", s=30, label=class_names[k])
ax.contour(xx, yy, m2.predict(grid).reshape(xx.shape), levels=[0.5, 1.5], colors="tab:red", linewidths=1.5)
ax.contour(xx, yy, s2.predict(grid).reshape(xx.shape), levels=[0.5, 1.5], colors="k",
           linestyles="--", linewidths=1.5)
ax.plot([], [], color="tab:red", label="LogReg, C=1")
ax.plot([], [], "k--", label="Linear SVM, C=1")
ax.set_xlabel("alcohol (станд.)")
ax.set_ylabel("color_intensity (станд.)")
ax.set_title("Границы логистической регрессии и линейного SVM")
ax.legend(loc="upper left")
plt.tight_layout()
plt.show()


# ======================================================================
# 6. Влияние $C$ в линейном SVM
# ======================================================================
rows, svm_C_models = [], {}
for C in C_values:
    model = SVC(kernel="linear", C=C).fit(Xtr2, y_train)
    svm_C_models[C] = model
    rows.append({"C": C,
                 "accuracy train": accuracy_score(y_train, model.predict(Xtr2)),
                 "опорных векторов": int(model.n_support_.sum())})
svm_C_table = pd.DataFrame(rows)
print(svm_C_table.round(4).to_string(index=False))

fig, axes = plt.subplots(1, 5, figsize=(22, 4.3), sharey=True)
for ax, C in zip(axes, C_values):
    model = svm_C_models[C]
    plot_boundary(ax, model, Xtr2, y_train.values,
                  f"C={C}: acc={accuracy_score(y_train, model.predict(Xtr2)):.3f}, SV={model.n_support_.sum()}",
                  support=model.support_vectors_, n=200)
axes[0].legend(loc="upper left", fontsize=8)
plt.tight_layout()
plt.show()

fig, ax1 = plt.subplots(figsize=(7, 4))
ax1.plot(svm_C_table["C"], svm_C_table["опорных векторов"], "o-", color=CLASS_COLORS[0], label="опорные векторы")
ax1.set_xscale("log")
ax1.set_xlabel("C (лог. шкала)")
ax1.set_ylabel("число опорных векторов")
ax2 = ax1.twinx()
ax2.plot(svm_C_table["C"], svm_C_table["accuracy train"], "s--", color=CLASS_COLORS[1], label="accuracy train")
ax2.set_ylabel("accuracy train")
fig.legend(loc="upper center", ncol=2)
ax1.set_title("Линейный SVM, 2 станд. признака")
plt.tight_layout()
plt.show()


# ======================================================================
# 7. Логистическая регрессия и линейный SVM
# ======================================================================
lr2, sv2 = logreg["2 станд."], svm_lin["2 станд."]
ytr = y_train.values

pred_lr, pred_sv = lr2.predict(Xtr2), sv2.predict(Xtr2)
wrong_lr, wrong_sv = np.where(pred_lr != ytr)[0], np.where(pred_sv != ytr)[0]
print("Ошибки на train: LogReg", len(wrong_lr), " SVM", len(wrong_sv))
print("Ошибаются обе модели:", len(np.intersect1d(wrong_lr, wrong_sv)),
      "| только LogReg:", len(np.setdiff1d(wrong_lr, wrong_sv)),
      "| только SVM:", len(np.setdiff1d(wrong_sv, wrong_lr)))
print("Модели расходятся в прогнозе на", int((pred_lr != pred_sv).sum()), "объектах train")

print("\nКоэффициенты LogReg (схема softmax, по строке на класс):")
print(pd.DataFrame(lr2.coef_, index=[f"класс {c}" for c in class_names], columns=TWO)
      .assign(intercept=lr2.intercept_).round(3).to_string())
print("\nКоэффициенты линейного SVM (схема «один против одного», по строке на пару):")
print(pd.DataFrame(sv2.coef_, index=["0 vs 1", "0 vs 2", "1 vs 2"], columns=TWO)
      .assign(intercept=sv2.intercept_).round(3).to_string())

print("\nСравнение выходов на нескольких объектах (включая ошибочные):")
idx = np.unique(np.r_[np.arange(3), wrong_lr[:3], wrong_sv[:3]])
cmp = pd.DataFrame({"y": ytr[idx], "LR pred": pred_lr[idx], "SVM pred": pred_sv[idx]})
cmp[[f"LR P({c})" for c in class_names]] = lr2.predict_proba(Xtr2[idx]).round(3)
cmp[[f"SVM df_{c}" for c in class_names]] = sv2.decision_function(Xtr2[idx]).round(3)
print(cmp.to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
for ax, model, name, wrong in [(axes[0], lr2, "Логистическая регрессия", wrong_lr),
                               (axes[1], sv2, "Линейный SVM", wrong_sv)]:
    plot_boundary(ax, model, Xtr2, ytr, f"{name}, C=1: ошибок {len(wrong)}")
    ax.scatter(Xtr2[wrong, 0], Xtr2[wrong, 1], marker="x", s=90, color="red", label="ошибка")
    ax.legend(loc="upper left", fontsize=8)
plt.tight_layout()
plt.show()

# Влияние C на логистическую регрессию на тех же двух признаках
rows = []
for C in C_values:
    m = LogisticRegression(C=C, max_iter=20000).fit(Xtr2, ytr)
    rows.append({"C": C, "LR accuracy": accuracy_score(ytr, m.predict(Xtr2)),
                 "LR норма коэф.": np.linalg.norm(m.coef_),
                 "SVM accuracy": svm_C_table.set_index("C").loc[C, "accuracy train"],
                 "SVM опорных": svm_C_table.set_index("C").loc[C, "опорных векторов"]})
print("\nВлияние C на двух признаках:")
print(pd.DataFrame(rows).round(4).to_string(index=False))


# ======================================================================
# 8. Нелинейный SVM
# ======================================================================
rbf = SVC(kernel="rbf", C=1, gamma=0.1).fit(Xtr2, ytr)
print("RBF-SVM (C=1, gamma=0.1): accuracy train =", round(accuracy_score(ytr, rbf.predict(Xtr2)), 4),
      " опорных векторов =", int(rbf.n_support_.sum()))
print("Linear SVM (C=1):          accuracy train =", round(accuracy_score(ytr, sv2.predict(Xtr2)), 4),
      " опорных векторов =", int(sv2.n_support_.sum()))

fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
plot_boundary(axes[0], sv2, Xtr2, ytr, "Линейный SVM, C=1", support=sv2.support_vectors_)
plot_boundary(axes[1], rbf, Xtr2, ytr, "RBF-SVM, C=1, γ=0.1", support=rbf.support_vectors_)
axes[0].legend(loc="upper left", fontsize=8)
plt.tight_layout()
plt.show()


# ======================================================================
# 9. Влияние $\gamma$
# ======================================================================
gammas = [0.01, 0.1, 1, 10, 100]
rows, rbf_models = [], {}
for g in gammas:
    model = SVC(kernel="rbf", C=1, gamma=g).fit(Xtr2, ytr)
    rbf_models[g] = model
    rows.append({"gamma": g,
                 "accuracy train": accuracy_score(ytr, model.predict(Xtr2)),
                 "опорных векторов": int(model.n_support_.sum())})
gamma_table = pd.DataFrame(rows)
print(gamma_table.round(4).to_string(index=False))


fig, axes = plt.subplots(1, 5, figsize=(22, 4.3), sharey=True)
for ax, g in zip(axes, gammas):
    model = rbf_models[g]
    plot_boundary(ax, model, Xtr2, ytr,
                  f"γ={g}: acc={accuracy_score(ytr, model.predict(Xtr2)):.3f}, SV={model.n_support_.sum()}",
                  support=model.support_vectors_, n=250)
axes[0].legend(loc="upper left", fontsize=8)
plt.tight_layout()
plt.show()

d = np.linspace(0, 3, 200)
fig, ax = plt.subplots(figsize=(7, 3.8))
for g in gammas:
    ax.plot(d, np.exp(-g * d ** 2), label=f"γ={g}")
ax.set_xlabel("расстояние ‖x − x′‖ (в станд. единицах)")
ax.set_ylabel("K(x, x′)")
ax.set_title("Область влияния точки в RBF-ядре")
ax.legend()
plt.tight_layout()
plt.show()


# ======================================================================
# 10. Итоговое сравнение на тестовой выборке
# ======================================================================
final_specs = {
    "LogReg (C=1)": lambda: LogisticRegression(C=1, max_iter=20000),
    "Linear SVM (C=1)": lambda: SVC(kernel="linear", C=1),
    "RBF-SVM (C=1, γ=0.1)": lambda: SVC(kernel="rbf", C=1, gamma=0.1),
}
final_models, final_rows, test_preds = {}, [], {}
for rep in ["13 станд.", "2 станд."]:
    Xtr, Xte = representations[rep]
    for mname, make in final_specs.items():
        model = make().fit(Xtr, y_train)
        final_models[(mname, rep)] = model
        pred = model.predict(Xte)
        test_preds[(mname, rep)] = pred
        final_rows.append({
            "Модель": mname, "Признаки": rep,
            "accuracy test": accuracy_score(y_test, pred),
            "log-loss test": log_loss(y_test, model.predict_proba(Xte)) if mname.startswith("LogReg") else np.nan,
            "ошибок": int((pred != y_test.values).sum()),
        })
print(pd.DataFrame(final_rows).round(4).to_string(index=False))

fig, axes = plt.subplots(2, 3, figsize=(13, 8))
for ax, key in zip(axes.ravel(), final_models):
    ConfusionMatrixDisplay(confusion_matrix(y_test, test_preds[key]), display_labels=class_names).plot(
        ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"{key[0]}\n{key[1]}", fontsize=9)
plt.tight_layout()
plt.show()

# Разбор одного ошибочно классифицированного объекта
yte = y_test.values
wrong_any = [i for i in range(len(yte)) if any(test_preds[k][i] != yte[i] for k in test_preds)]
print("Тестовые объекты, где ошибается хотя бы одна модель (позиции):", wrong_any)
i = wrong_any[0]
obj_id = y_test.index[i]
print(f"\nРазбираем объект с индексом {obj_id} (позиция {i} в test), истинный класс: {class_names[yte[i]]}")
print("Исходные значения alcohol и color_intensity:", X_test.iloc[i][TWO].to_dict())
print("Стандартизованные:", X_test_std.iloc[i][TWO].round(3).to_dict())
rows = []
for (mname, rep), model in final_models.items():
    x = representations[rep][1][i:i + 1]
    row = {"Модель": mname, "Признаки": rep, "прогноз": class_names[model.predict(x)[0]]}
    if hasattr(model, "predict_proba") and mname.startswith("LogReg"):
        row["оценки"] = "P = " + str(model.predict_proba(x).round(3)[0])
    else:
        row["оценки"] = "df = " + str(model.decision_function(x).round(3)[0])
    rows.append(row)
print(pd.DataFrame(rows).to_string(index=False))

fig, ax = plt.subplots()
plot_boundary(ax, final_models[("Linear SVM (C=1)", "2 станд.")], Xtr2, ytr,
              "Положение разбираемого тестового объекта (граница линейного SVM)")
x_obj = representations["2 станд."][1][i]
ax.scatter(*x_obj, marker="*", s=350, color="gold", edgecolor="k", zorder=5,
           label=f"тестовый объект (класс {class_names[yte[i]]})")
ax.legend(loc="upper left", fontsize=8)
plt.tight_layout()
plt.show()


# ======================================================================
# 11. Итоговая таблица
# ======================================================================
summary_rows = []
for (mname, rep), model in final_models.items():
    Xtr, Xte = representations[rep]
    is_lr = mname.startswith("LogReg")
    summary_rows.append({
        "Модель": mname.split(" (")[0],
        "Признаки": rep,
        "C": 1,
        "γ": 0.1 if "RBF" in mname else np.nan,
        "train accuracy": accuracy_score(y_train, model.predict(Xtr)),
        "test accuracy": accuracy_score(y_test, model.predict(Xte)),
        "test log-loss": log_loss(y_test, model.predict_proba(Xte)) if is_lr else np.nan,
        "опорных векторов": np.nan if is_lr else int(model.n_support_.sum()),
    })
summary = pd.DataFrame(summary_rows)
print(summary.round(4).to_string(index=False))


# ======================================================================
# 12. Сохранение результатов
# ======================================================================
OUT = "results_wine"
os.makedirs(OUT, exist_ok=True)

X.assign(target=y).to_csv(f"{OUT}/wine_full.csv")                     # исходные данные
X_train.assign(target=y_train).to_csv(f"{OUT}/train.csv")             # обучающая часть
X_test.assign(target=y_test).to_csv(f"{OUT}/test.csv")                # тестовая часть
pd.Series(X_train.index, name="index").to_csv(f"{OUT}/train_index.csv", index=False)
pd.Series(X_test.index, name="index").to_csv(f"{OUT}/test_index.csv", index=False)

scaler_params = {"features": feature_names,
                 "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
                 "split": {"test_size": 0.30, "stratify": True, "random_state": RANDOM_STATE},
                 "two_features": TWO}
with open(f"{OUT}/scaler_params.json", "w", encoding="utf-8") as f:
    json.dump(scaler_params, f, ensure_ascii=False, indent=2)

model_params = {}
for (mname, rep), model in final_models.items():
    entry = {"params": {k: v for k, v in model.get_params().items() if isinstance(v, (int, float, str, type(None)))}}
    if hasattr(model, "coef_"):
        entry["coef"] = np.asarray(model.coef_).tolist()
        entry["intercept"] = np.asarray(model.intercept_).tolist()
    if hasattr(model, "n_support_"):
        entry["n_support"] = model.n_support_.tolist()
    model_params[f"{mname} | {rep}"] = entry
with open(f"{OUT}/model_params.json", "w", encoding="utf-8") as f:
    json.dump(model_params, f, ensure_ascii=False, indent=2)

joblib.dump({"scaler": scaler, "models": final_models}, f"{OUT}/models.joblib")

summary.to_csv(f"{OUT}/final_metrics.csv", index=False)
lr_C_table.to_csv(f"{OUT}/logreg_C_13std.csv", index=False)
svm_C_table.to_csv(f"{OUT}/linear_svm_C_2std.csv", index=False)
gamma_table.to_csv(f"{OUT}/rbf_gamma_2std.csv", index=False)

print("Сохранено в", OUT + ":")
for name in sorted(os.listdir(OUT)):
    print("  ", name)

# Как воспользоваться тем же разбиением в следующей работе:
train_idx = pd.read_csv(f"{OUT}/train_index.csv")["index"].values
assert (X.loc[train_idx].index == X_train.index).all()
print("Проверка: разбиение восстанавливается по сохранённым индексам.")
