# ======================================================================
# 1. Данные и разбиение
# ======================================================================
from inspect import signature

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, ConfusionMatrixDisplay, f1_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.tree import DecisionTreeClassifier

SEED = 7
SCORING = "f1_macro"

data = load_breast_cancer(as_frame=True)
X = data.data
malignant_index = list(data.target_names).index("malignant")
y = (data.target == malignant_index).astype(int).rename("malignant")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=SEED
)
splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
cv = list(splitter.split(X_train, y_train))

print(pd.DataFrame({
    "все данные": y.value_counts(),
    "train": y_train.value_counts(),
    "test": y_test.value_counts(),
}).sort_index().rename_axis("класс"))


# ======================================================================
# 2. Сравнение моделей и настройка на train
# ======================================================================
ada_signature = signature(AdaBoostClassifier).parameters
ada_tree_param = "estimator" if "estimator" in ada_signature else "base_estimator"
ada_options = {ada_tree_param: DecisionTreeClassifier(max_depth=1, random_state=SEED)}
algorithm = ada_signature.get("algorithm")
if algorithm is not None and algorithm.default == "SAMME.R":
    ada_options["algorithm"] = "SAMME"

tree_counts = [25, 50, 100]
learning_rates = [0.05, 0.1, 0.5]
candidates = {
    "Дерево": (
        DecisionTreeClassifier(random_state=SEED),
        {"max_depth": [1, 2, 4, 8, None]},
    ),
    "Random Forest": (
        RandomForestClassifier(random_state=SEED),
        {"max_depth": [2, 4, 8, None], "n_estimators": tree_counts},
    ),
    "AdaBoost": (
        AdaBoostClassifier(random_state=SEED, **ada_options),
        {
            f"{ada_tree_param}__max_depth": [1, 2, 3],
            "n_estimators": tree_counts,
            "learning_rate": learning_rates,
        },
    ),
    "Gradient Boosting": (
        GradientBoostingClassifier(random_state=SEED),
        {
            "max_depth": [1, 2, 3],
            "n_estimators": tree_counts,
            "learning_rate": learning_rates,
        },
    ),
}


# ======================================================================
# 2. Сравнение моделей: поиск по сетке
# ======================================================================
N_JOBS = 6

searches = {}
rows = []
for name, (model, grid) in candidates.items():
    search = GridSearchCV(model, grid, cv=cv, scoring=SCORING, refit=True, n_jobs=N_JOBS)
    search.fit(X_train, y_train)
    searches[name] = search
    best = search.best_index_
    rows.append({
        "модель": name,
        "конфигураций": len(search.cv_results_["params"]),
        "лучшие параметры": ", ".join(f"{k.split('__')[-1]}={v}" for k, v in search.best_params_.items()),
        "macro-F1 CV": search.best_score_,
        "Std CV": search.cv_results_["std_test_score"][best],
    })

cv_table = pd.DataFrame(rows).sort_values("macro-F1 CV", ascending=False, ignore_index=True)
print(cv_table.round(4).to_string(index=False))

# Насколько близки соседние конфигурации
for name in list(candidates)[1:]:
    res = pd.DataFrame(searches[name].cv_results_).sort_values("rank_test_score", kind="stable").head(4)
    print(f"\n{name}: четыре лучшие конфигурации")
    for _, r in res.iterrows():
        params = ", ".join(f"{k.split('__')[-1]}={v}" for k, v in r["params"].items())
        print(f"  {r['mean_test_score']:.4f} ± {r['std_test_score']:.4f}  {params}")


# ======================================================================
# 3. Кривая качества и выбор модели
# ======================================================================
# Кривая строится для ансамбля с лучшим средним macro-F1 на CV
ensembles = [name for name in searches if name != "Дерево"]
curve_name = max(ensembles, key=lambda name: searches[name].best_score_)
curve_search = searches[curve_name]
curve_base = clone(curve_search.best_estimator_)
print("Ансамбль для кривой:", curve_name, curve_search.best_params_)

n_values = [10, 25, 50, 100, 150, 200, 300]
curve_rows = []
for n in n_values:
    scores = cross_val_score(clone(curve_base).set_params(n_estimators=n),
                             X_train, y_train, cv=cv, scoring=SCORING, n_jobs=N_JOBS)
    curve_rows.append({"n_estimators": n, "среднее": scores.mean(), "Std": np.std(scores, ddof=0),
                       **{f"фолд {i}": s for i, s in enumerate(scores, 1)}})
curve = pd.DataFrame(curve_rows)
print(curve.round(4).to_string(index=False))

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(curve["n_estimators"], curve["среднее"], "o-", color="#203F5B", label="среднее по 5 фолдам")
ax.fill_between(curve["n_estimators"], curve["среднее"] - curve["Std"], curve["среднее"] + curve["Std"],
                color="#203F5B", alpha=0.2, label="± Std")
ax.set(xlabel="n_estimators", ylabel="macro-F1 (CV)", title=f"{curve_name}: качество и число деревьев")
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
plt.show()

# Итоговый выбор: победители сеток и все точки кривой.
# Простота при точном равенстве: меньше деревьев, затем меньше глубина.
options = []
for name, search in searches.items():
    options.append((name, search.best_estimator_, search.best_score_))
for _, r in curve.iterrows():
    options.append((curve_name, clone(curve_base).set_params(n_estimators=int(r["n_estimators"])), r["среднее"]))

def complexity(model):
    params = model.get_params()
    depth = params.get("max_depth", params.get(f"{ada_tree_param}__max_depth"))
    return params.get("n_estimators", 1), np.inf if depth is None else depth

top_score = max(score for _, _, score in options)
tied = [o for o in options if np.isclose(o[2], top_score, rtol=0, atol=1e-12)]
final_name, final_estimator, final_cv = min(tied, key=lambda o: complexity(o[1]))
final_estimator = clone(final_estimator)
final_params = {k: v for k, v in final_estimator.get_params().items()
                if k in {"n_estimators", "learning_rate", "max_depth", f"{ada_tree_param}__max_depth"}}
print("\nВариантов с наибольшим средним:", len(tied))
print("Итоговая модель:", final_name, final_params, f"| macro-F1 CV = {final_cv:.4f}")


# ======================================================================
# 4. Итоговая оценка на test
# ======================================================================
final_model = clone(final_estimator).fit(X_train, y_train)

y_pred = final_model.predict(X_test)
class1_column = list(final_model.classes_).index(1)
proba = final_model.predict_proba(X_test)[:, class1_column]

print("Модель:", final_name, final_params)
print(f"accuracy = {accuracy_score(y_test, y_pred):.4f}")
print(f"macro-F1 = {f1_score(y_test, y_pred, average='macro'):.4f}")
print(f"ROC-AUC  = {roc_auc_score(y_test, proba):.4f}")

fig, ax = plt.subplots(figsize=(5, 4.3))
display = ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred, labels=[0, 1], display_labels=["0 (benign)", "1 (malignant)"],
    cmap="Blues", colorbar=False, ax=ax)
ax.set(xlabel="Прогноз", ylabel="Истина", title=f"{final_name}: матрица ошибок на test")
fig.tight_layout()
plt.show()

tn, fp, fn, tp = display.confusion_matrix.ravel()
print(f"Злокачественные, отнесённые к доброкачественным (FN): {fn} из {tp + fn}")
print(f"Доброкачественные, отнесённые к злокачественным (FP): {fp} из {tn + fp}")
