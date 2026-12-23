# ======================================================================
# Загрузка исходного набора Spambase
# ======================================================================
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile
import io
import os
import warnings
import pandas as pd

# Новые версии sklearn сообщают об устаревании параметров C и probability.
# Скрываем только FutureWarning (в том числе в процессах n_jobs); предупреждения о несходимости остаются.
warnings.filterwarnings("ignore", category=FutureWarning)
os.environ["PYTHONWARNINGS"] = "ignore::FutureWarning"

archive_path = Path("spambase.zip")
if not archive_path.exists():
    url = "https://archive.ics.uci.edu/static/public/94/spambase.zip"
    with urlopen(url, timeout=60) as response:
        archive_path.write_bytes(response.read())

with ZipFile(archive_path) as archive:
    names_text = archive.read("spambase.names").decode("utf-8")
    feature_names = [
        line.split(":", 1)[0].strip()
        for line in names_text.splitlines()
        if line.strip() and not line.lstrip().startswith("|") and ":" in line
    ]
    df = pd.read_csv(
        io.BytesIO(archive.read("spambase.data")),
        header=None, names=feature_names + ["spam"]
    )

print("Размер исходной таблицы:", df.shape)
print(df.head().to_string())


# ======================================================================
# Задание 1. Проверка данных
# ======================================================================
# Проверка и очистка данных
feature_cols = [c for c in df.columns if c != "spam"]

def class_table(labels):
    counts = labels.value_counts().sort_index()
    return pd.DataFrame({"объектов": counts, "доля": (counts / len(labels)).round(4)})

print("Классы в исходных данных (1 — спам):")
print(class_table(df["spam"]))
print("\nТипы данных:", df.dtypes.value_counts().to_dict())
print("Пропусков всего:", int(df.isna().sum().sum()))

# keep=False помечает все строки повторяющихся групп, а не только вторые вхождения
dup_mask = df.duplicated(subset=feature_cols, keep=False)
dup_groups = df.loc[dup_mask].groupby(feature_cols)["spam"]
print("\nСтрок в повторяющихся группах:", int(dup_mask.sum()))
print("Число таких групп:", dup_groups.ngroups)
print("Групп с противоречивыми метками:", int((dup_groups.nunique() > 1).sum()))

# Исходные индексы сохраняются: reset_index не вызываем
df_clean = df.loc[~dup_mask].copy()
assert not df_clean.duplicated(subset=feature_cols).any()

X = df_clean[feature_cols]
y = df_clean["spam"]
print("\nРазмер очищенной таблицы:", df_clean.shape)
print("Удалено строк:", len(df) - len(df_clean))
print("Классы после очистки:")
print(class_table(y))


# ======================================================================
# Задание 2. Разделение данных
# ======================================================================
# Разбиения и общие фолды CV
from sklearn.model_selection import StratifiedKFold, train_test_split

SEED = 7

X_rest, X_test, y_rest, y_test = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=SEED)
X_fit, X_threshold, y_fit, y_threshold = train_test_split(
    X_rest, y_rest, test_size=0.20, stratify=y_rest, random_state=SEED)

# Список конкретных пар индексов: все модели получают одни и те же фолды
splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
folds = list(splitter.split(X_fit, y_fit))

parts = {"fit": (X_fit, y_fit), "threshold": (X_threshold, y_threshold), "test": (X_test, y_test)}
print(pd.DataFrame([
    {"часть": name, "объектов": len(yp), "доля данных": round(len(yp) / len(y), 3),
     "обычных": int((yp == 0).sum()), "спама": int((yp == 1).sum()),
     "доля спама": round(yp.mean(), 4)}
    for name, (Xp, yp) in parts.items()
]).to_string(index=False))

# Проверка: ни общих индексов, ни одинаковых векторов признаков
names = list(parts)
for i, a in enumerate(names):
    for b in names[i + 1:]:
        Xa, Xb = parts[a][0], parts[b][0]
        common_idx = set(Xa.index) & set(Xb.index)
        common_rows = set(map(tuple, Xa.to_numpy())) & set(map(tuple, Xb.to_numpy()))
        print(f"{a} и {b}: общих индексов {len(common_idx)}, общих векторов {len(common_rows)}")
        assert not common_idx and not common_rows

print("Размеры фолдов (train, validation):", [(len(tr), len(va)) for tr, va in folds])


# ======================================================================
# Задание 3. Базовое сравнение
# ======================================================================
# Сравнение по CV
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, make_scorer, precision_score, recall_score
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

N_JOBS = 6

# Обычный F1 класса 1; при нулевом знаменателе метрика равна 0
f1_scorer = make_scorer(f1_score, pos_label=1, zero_division=0)
scoring = {
    "f1": f1_scorer,
    "accuracy": "accuracy",
    "precision": make_scorer(precision_score, pos_label=1, zero_division=0),
    "recall": make_scorer(recall_score, pos_label=1, zero_division=0),
}

def make_logreg(C=1):
    return Pipeline([("scaler", StandardScaler()),
                     ("clf", LogisticRegression(C=C, max_iter=5000))])

def make_svm(C=1, gamma="scale"):
    return Pipeline([("scaler", StandardScaler()),
                     ("clf", SVC(kernel="rbf", C=C, gamma=gamma, probability=False))])

baselines = {
    "Константный": DummyClassifier(strategy="most_frequent"),
    "Логистическая регрессия": make_logreg(),
    "SVM (RBF)": make_svm(),
}

rows = []
for name, model in baselines.items():
    cvres = cross_validate(model, X_fit, y_fit, cv=folds, scoring=scoring,
                           return_train_score=True, n_jobs=N_JOBS)
    rows.append({
        "модель": name,
        "F1 train": cvres["train_f1"].mean(),
        "F1 val": cvres["test_f1"].mean(),
        "Std F1 val": cvres["test_f1"].std(),
        "accuracy": cvres["test_accuracy"].mean(),
        "precision": cvres["test_precision"].mean(),
        "recall": cvres["test_recall"].mean(),
    })
baseline_table = pd.DataFrame(rows).set_index("модель")
print(baseline_table.round(4).to_string())


# ======================================================================
# Задание 4. Подбор гиперпараметров
# ======================================================================
# GridSearchCV и выбор модели
from sklearn.model_selection import GridSearchCV, ParameterGrid

logreg_grid = {"clf__C": [0.01, 0.1, 1, 10, 100]}
svm_grid = {"clf__C": [0.1, 1, 10, 100], "clf__gamma": [0.001, 0.01, 0.1]}

for name, grid in [("Логистическая регрессия", logreg_grid), ("SVM", svm_grid)]:
    n = len(ParameterGrid(grid))
    print(f"{name}: конфигураций {n}, обучений на фолдах {n * len(folds)}, плюс 1 обучение при refit")

def run_grid(model, grid):
    search = GridSearchCV(model, grid, scoring=f1_scorer, cv=folds, refit=True,
                          return_train_score=True, n_jobs=N_JOBS)
    return search.fit(X_fit, y_fit)

def top_candidates(search, k=3):
    columns = {"params": "параметры", "mean_train_score": "F1 train",
               "mean_test_score": "F1 val", "std_test_score": "Std F1 val",
               "mean_fit_time": "время fit, с"}
    res = pd.DataFrame(search.cv_results_).sort_values("rank_test_score", kind="stable")
    res = res[list(columns)].rename(columns=columns).head(k).reset_index(drop=True)
    res["параметры"] = res["параметры"].map(
        lambda p: ", ".join(f"{key.split('__')[1]}={value:.4g}" for key, value in p.items()))
    return res.round(4)

logreg_search = run_grid(make_logreg(), logreg_grid)
svm_search = run_grid(make_svm(), svm_grid)

for name, search in [("Логистическая регрессия", logreg_search), ("SVM", svm_search)]:
    print(f"\n{name}: три лучших кандидата")
    print(top_candidates(search).to_string(index=False))

# Порядок важен: при точном равенстве max() оставит первый вариант, то есть
# логистическую регрессию. Дополнительное задание выполняется, поэтому
# окончательно победитель фиксируется в следующем блоке, после случайного поиска.
searches = {"Логистическая регрессия (сетка)": logreg_search, "SVM (сетка)": svm_search}
leader = max(searches, key=lambda name: searches[name].best_score_)
print("\nЛидер по двум сеткам:", leader, searches[leader].best_params_)


# ======================================================================
# Дополнительно к заданию 4. Случайный поиск
# ======================================================================
# Сравнение со случайным поиском и фиксация победителя
from scipy.stats import loguniform
from sklearn.model_selection import RandomizedSearchCV

svm_random = RandomizedSearchCV(
    make_svm(), {"clf__C": loguniform(0.1, 100), "clf__gamma": loguniform(0.001, 0.1)},
    n_iter=12, scoring=f1_scorer, cv=folds, refit=True, random_state=SEED,
    return_train_score=True, n_jobs=N_JOBS).fit(X_fit, y_fit)

print("Случайный поиск, три лучших кандидата")
print(top_candidates(svm_random).to_string(index=False))

def total_fit_time(search):
    # Суммарное время обучений на фолдах, без учёта распараллеливания
    return search.cv_results_["mean_fit_time"].sum() * len(folds)

print()
print(pd.DataFrame([
    {"поиск SVM": name, "кандидатов": len(s.cv_results_["params"]),
     "лучший F1 val": round(s.best_score_, 4), "сумма времени fit, с": round(total_fit_time(s), 2)}
    for name, s in [("сетка", svm_search), ("случайный", svm_random)]
]).to_string(index=False))

# Случайный поиск добавлен последним: при равенстве остаётся результат сетки
searches["SVM (случайный поиск)"] = svm_random
winner_name = max(searches, key=lambda name: searches[name].best_score_)
winner_search = searches[winner_name]
final_model = winner_search.best_estimator_   # обучена только на X_fit
winner_params = winner_search.best_params_
b = winner_search.best_index_
print("\nПобедитель:", winner_name)
print("Параметры:", winner_params)
print(f"F1 train = {winner_search.cv_results_['mean_train_score'][b]:.4f}, "
      f"F1 val = {winner_search.best_score_:.4f} ± {winner_search.cv_results_['std_test_score'][b]:.4f}")


# ======================================================================
# Задание 5. Кривые и диагностика
# ======================================================================
# Валидационная кривая и кривая обучения
import matplotlib.pyplot as plt
import numpy as np
from sklearn.base import clone
from sklearn.model_selection import learning_curve

TRAIN_COLOR, VAL_COLOR = "#203F5B", "#B6653D"

res = logreg_search.cv_results_
C_values = np.array(logreg_grid["clf__C"], dtype=float)

# clone создаёт новый необученный Pipeline, сохранённый победитель не меняется
sizes, lc_train, lc_val = learning_curve(
    clone(final_model), X_fit, y_fit, cv=folds, scoring=f1_scorer,
    train_sizes=[0.2, 0.4, 0.6, 0.8, 1.0], n_jobs=N_JOBS)

def draw(ax, x, train_mean, val_mean, val_std):
    ax.plot(x, train_mean, "o-", color=TRAIN_COLOR, label="train")
    ax.plot(x, val_mean, "s-", color=VAL_COLOR, label="validation")
    ax.fill_between(x, val_mean - val_std, val_mean + val_std,
                    color=VAL_COLOR, alpha=0.2, label="validation ± Std")
    ax.set_ylabel("F1 (спам)")
    ax.grid(alpha=0.3)
    ax.legend()

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
draw(axes[0], C_values, res["mean_train_score"], res["mean_test_score"], res["std_test_score"])
axes[0].set_xscale("log")
axes[0].set_xlabel("C (логарифмический масштаб)")
axes[0].set_title("Логистическая регрессия: валидационная кривая")
draw(axes[1], sizes, lc_train.mean(axis=1), lc_val.mean(axis=1), lc_val.std(axis=1))
axes[1].set_xlabel("Число обучающих объектов")
axes[1].set_title(f"{winner_name}: кривая обучения")
fig.tight_layout()
plt.show()

print("Валидационная кривая")
print(pd.DataFrame({"C": C_values, "F1 train": res["mean_train_score"],
                    "F1 val": res["mean_test_score"], "Std": res["std_test_score"]}).round(4).to_string(index=False))
print("\nКривая обучения")
print(pd.DataFrame({"объектов": sizes, "F1 train": lc_train.mean(axis=1), "F1 val": lc_val.mean(axis=1),
                    "Std": lc_val.std(axis=1),
                    "разрыв": lc_train.mean(axis=1) - lc_val.mean(axis=1)}).round(4).to_string(index=False))


# ======================================================================
# Задание 6. Выбор порога
# ======================================================================
# Кривые качества и выбор порога по валидации
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

print("Порядок классов:", final_model.classes_)
assert list(final_model.classes_) == [0, 1]

s_val = final_model.decision_function(X_threshold)

def threshold_metrics(y_true, score, t):
    y_true = np.asarray(y_true)
    pred = (score >= t).astype(int)
    tp = int(((pred == 1) & (y_true == 1)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    return {"порог": t, "precision": precision, "recall": recall, "F1": f1,
            "FP": fp, "FN": fn, "положительных": tp + fp}

MIN_PRECISION = 0.95
candidates_t = np.unique(np.append(s_val, 0.0))
threshold_table = pd.DataFrame([threshold_metrics(y_threshold, s_val, t) for t in candidates_t])
allowed = threshold_table[(threshold_table["precision"] >= MIN_PRECISION)
                          & (threshold_table["положительных"] > 0)]
print("Проверено порогов:", len(threshold_table), "| допустимых:", len(allowed))

if len(allowed):
    best = allowed.sort_values(["recall", "precision", "порог"], ascending=False).iloc[0]
    chosen_t = float(best["порог"])
else:
    chosen_t = 0.0
    print("Допустимого порога нет, оставлен t = 0; условие precision >= 0.95 не выполнено")
print("Выбранный порог:", chosen_t)

roc_auc_val = roc_auc_score(y_threshold, s_val)
print(f"ROC-AUC на валидации: {roc_auc_val:.4f}")
val_compare = pd.DataFrame([threshold_metrics(y_threshold, s_val, t) for t in (0.0, chosen_t)],
                           index=["базовый", "выбранный"])

fpr, tpr, _ = roc_curve(y_threshold, s_val)
prec, rec, _ = precision_recall_curve(y_threshold, s_val)
n_neg, n_pos = int((y_threshold == 0).sum()), int((y_threshold == 1).sum())

fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
axes[0].plot(fpr, tpr, color=TRAIN_COLOR, label=f"ROC-AUC = {roc_auc_val:.3f}")
axes[0].plot([0, 1], [0, 1], "--", color="gray", label="случайный score")
axes[1].plot(rec, prec, color=TRAIN_COLOR,
             label=f"AP = {average_precision_score(y_threshold, s_val):.3f}")
axes[1].axhline(MIN_PRECISION, ls="--", color="gray", label="precision = 0.95")
for (name, row), marker, color in zip(val_compare.iterrows(), "os", (TRAIN_COLOR, VAL_COLOR)):
    label = f"{name}: t = {row['порог']:.3f}"
    axes[0].plot(row["FP"] / n_neg, row["recall"], marker, color=color, ms=8, label=label)
    axes[1].plot(row["recall"], row["precision"], marker, color=color, ms=8, label=label)
axes[0].set(xlabel="Доля ложных тревог (FPR)", ylabel="Recall (TPR)", title="ROC-кривая, валидация")
axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision–Recall, валидация", ylim=(0.35, 1.02))
for ax in axes:
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right" if ax is axes[0] else "lower left")
fig.tight_layout()
plt.show()

print(val_compare.round(4).to_string())


# ======================================================================
# Задание 7. Итоговый тест и ошибки
# ======================================================================
# Итоговые метрики, матрицы ошибок и примеры ошибок
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix

s_test = final_model.decision_function(X_test)
roc_auc_test = roc_auc_score(y_test, s_test)

thresholds = {"0": 0.0, "Выбранный": chosen_t}
preds = {name: (s_test >= t).astype(int) for name, t in thresholds.items()}
matrices = {name: confusion_matrix(y_test, p, labels=[0, 1]) for name, p in preds.items()}

test_table = pd.DataFrame([
    {"порог": name, "t": thresholds[name], "accuracy": accuracy_score(y_test, p),
     "precision": precision_score(y_test, p, zero_division=0),
     "recall": recall_score(y_test, p, zero_division=0),
     "F1": f1_score(y_test, p, zero_division=0),
     "FP": matrices[name][0, 1], "FN": matrices[name][1, 0], "ROC-AUC": roc_auc_test}
    for name, p in preds.items()
])
print(test_table.round(4).to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
for ax, (name, cm) in zip(axes, matrices.items()):
    ConfusionMatrixDisplay(cm, display_labels=["0 (обычное)", "1 (спам)"]).plot(
        ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set(xlabel="Прогноз", ylabel="Истина", title=f"Тест, порог t = {thresholds[name]:.3f}")
fig.tight_layout()
plt.show()

# Ручная проверка для выбранного порога
pred = preds["Выбранный"]
tn, fp, fn, tp = matrices["Выбранный"].ravel()
p_hand = tp / (tp + fp)
r_hand = tp / (tp + fn)
f_hand = 2 * p_hand * r_hand / (p_hand + r_hand)
print(f"TN={tn}, FP={fp}, FN={fn}, TP={tp}")
print(f"precision = {tp}/({tp}+{fp}) = {p_hand:.4f}")
print(f"recall    = {tp}/({tp}+{fn}) = {r_hand:.4f}")
print(f"F1        = 2PR/(P+R) = {f_hand:.4f}")
assert np.allclose([p_hand, r_hand, f_hand],
                   [precision_score(y_test, pred), recall_score(y_test, pred), f1_score(y_test, pred)])
print("Совпадает с scikit-learn")

# Ошибки: самые уверенные FP и FN (дальше всего от порога)
errors = pd.DataFrame({"истина": y_test, "прогноз": pred, "score": s_test}, index=y_test.index)
errors["|s-t|"] = (errors["score"] - chosen_t).abs()
errors = errors[errors["истина"] != errors["прогноз"]].sort_values("|s-t|", ascending=False)
fp_rows = errors[errors["истина"] == 0]
fn_rows = errors[errors["истина"] == 1]
examples = pd.concat([fp_rows.head(2), fn_rows.head(3)])
examples.insert(0, "тип", np.where(examples["истина"] == 0, "FP", "FN"))
print("\nПримеры ошибок (в индексе — номер строки исходной таблицы)")
print(examples.round(3).to_string())

shown = ["word_freq_remove", "word_freq_free", "word_freq_your", "word_freq_george", "word_freq_hp",
         "char_freq_!", "char_freq_$", "capital_run_length_average", "capital_run_length_total"]
comparison = pd.DataFrame({"среднее: обычные (fit)": X_fit.loc[y_fit == 0, shown].mean(),
                           "среднее: спам (fit)": X_fit.loc[y_fit == 1, shown].mean()})
for kind, part in [("FP", fp_rows), ("FN", fn_rows)]:
    if len(part):
        comparison[f"{kind}, строка {part.index[0]}"] = X_test.loc[part.index[0], shown]
    else:
        print("Ошибок типа", kind, "нет")
print(comparison.round(3).to_string())
