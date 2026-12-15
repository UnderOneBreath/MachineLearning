import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

plt.rcParams.update({"figure.figsize": (8, 4.5), "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False})
COLORS = ["#203F5B", "#B6653D"]

rng = np.random.default_rng(42)
X = np.column_stack((rng.uniform(0.2, 12, 300),
                     rng.uniform(15, 75, 300)))

y = (X[:, 1] + 2 * X[:, 0] >= 52).astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=19)

print("Обучение:", X_train.shape,
      "Тест:", X_test.shape)
print("Число объектов каждого класса в обучении:", np.bincount(y_train))
print(pd.DataFrame(X_train[:5], columns=["Масса, кг", "Длина, см"]).to_string(index=False))

for label, marker in [(0, "o"), (1, "s")]:
    plt.scatter(X_train[y_train == label, 0], X_train[y_train == label, 1],
                color=COLORS[label], marker=marker, alpha=0.75,
                label=f"Класс {label}")
plt.xlabel("Масса, кг")
plt.ylabel("Длина, см")
plt.title("Обучающие посылки")
plt.legend()
plt.tight_layout()
plt.show()

mu = X_train.mean(axis=0)
sigma = X_train.std(axis=0)  # ddof=0
sigma = np.where(sigma == 0, 1.0, sigma)
X_train_std = (X_train - mu) / sigma
# X_val_std = (X_val - mu) / sigma
X_test_std = (X_test - mu) / sigma

print("Среднее после:", np.round(X_train_std.mean(axis=0), 10))
print("Стандартное отклонение после:", X_train_std.std(axis=0))

class Perceptron:
    def __init__(self, eta=0.1, n_iter=30, random_state=1):
        self.eta, self.n_iter, self.random_state = eta, n_iter, random_state

    def fit(self, X, y):
        self.w_ = np.random.RandomState(self.random_state).normal(0, 0.01, X.shape[1])
        self.b_ = 0.0
        self.errors_ = []
        for _ in range(self.n_iter):
            updates = 0
            for xi, target in zip(X, y):
                prediction = self.predict(xi.reshape(1, -1))[0]
                delta = self.eta * (target - prediction)
                self.w_ += delta * xi
                self.b_ += delta
                updates += int(delta != 0)
                # print(updates)
            self.errors_.append(updates)
        return self

    def predict(self, X):
        return (X @ self.w_ + self.b_ >= 0).astype(int)

ppn = Perceptron(eta=0.1, n_iter=40, random_state=1).fit(X_train_std, y_train)
# print("Accuracy на валидации:", np.mean(ppn.predict(X_val_std) == y_val))
print("Обновления по эпохам:", ppn.errors_)
plt.plot(np.arange(1, len(ppn.errors_) + 1), ppn.errors_, color=COLORS[0])
plt.xlabel("Эпоха")
plt.ylabel("Число обновлений")
plt.title("Обучение персептрона")
plt.tight_layout()
plt.show()

class AdalineGD:
    def __init__(self, eta=0.1, n_iter=30, random_state=None):
        self.eta, self.n_iter, self.random_state = eta, n_iter, random_state

    def fit(self, X, y):
        if self.random_state is None:
            self.w_ = np.zeros(X.shape[1], dtype=float)
        else:
            self.w_ = np.random.RandomState(self.random_state).normal(0, 0.01, X.shape[1])
        self.b_ = 0.0
        self.losses_ = []
        self.diverged_ = False
        for _ in range(self.n_iter):
            z = self.net_input(X)
            error = y - z
            loss = np.mean(error ** 2)
            self.losses_.append(float(loss))
            if not np.isfinite(loss) or loss > 1e12:
                self.diverged_ = True
                break
            self.w_ += self.eta * (2 / X.shape[0]) * (X.T @ error)
            self.b_ += self.eta * 2 * np.mean(error)
        return self

    def net_input(self, X):
        return X @ self.w_ + self.b_

    def predict(self, X):
        return (self.net_input(X) >= 0.5).astype(int)

ada = AdalineGD(eta=0.1, n_iter=200).fit(X_train_std, y_train)
print("Итоговая MSE на обучении:", np.mean((y_train - ada.net_input(X_train_std))**2))
# print("Accuracy на валидации:", np.mean(ada.predict(X_val_std) == y_val))
plt.plot(np.arange(1, len(ada.losses_) + 1), ada.losses_, color=COLORS[0])
plt.xlabel("Эпоха")
plt.ylabel("MSE до обновления")
plt.title("Обучение Adaline")
plt.tight_layout()
plt.show()

validation_rows = []
models = {}
for eta in [0.001, 0.01, 0.1, 0.5]:
    model = AdalineGD(eta=eta, n_iter=200).fit(X_train_std, y_train)
    models[eta] = model
    validation_rows.append({
        "eta": eta,
        "MSE_train": model.losses_[-1],
    })
    plt.plot(np.arange(1, len(model.losses_) + 1), model.losses_, label=f"eta={eta}")

validation_table = pd.DataFrame(validation_rows)
best_eta = float(validation_table.loc[validation_table["MSE_train"].idxmin(), "eta"])
best_model = models[best_eta]
print(validation_table.to_string(index=False))
print("Выбрано eta:", best_eta)
plt.xlabel("Эпоха")
plt.ylabel("MSE до обновления")
plt.title("Сравнение скоростей обучения")
plt.legend()
plt.tight_layout()
plt.show()

X_train_g = X_train.copy()
# X_val_g = X_val.copy()
X_train_g[:, 0] *= 1000
# X_val_g[:, 0] *= 1000

mu_g = X_train_g.mean(axis=0)
sigma_g = X_train_g.std(axis=0)
sigma_g = np.where(sigma_g == 0, 1.0, sigma_g)
X_train_g_std = (X_train_g - mu_g) / sigma_g
# X_val_g_std = (X_val_g - mu_g) / sigma_g

print("Максимальное различие стандартизованных данных:",
      np.max(np.abs(X_train_std - X_train_g_std)))

regimes = [
    ("кг, исходные", X_train, 0.0001),
    ("г, исходные", X_train_g, 0.0001),
    ("кг, стандартизация", X_train_std, 0.1),
    ("г, стандартизация", X_train_g_std, 0.1),
]
unit_rows = []
unit_models = {}
for name, X_fit, eta in regimes:
    model = AdalineGD(eta=eta, n_iter=200).fit(X_fit, y_train)
    unit_models[name] = model
    unit_rows.append({
        "Режим": name, "eta": eta,
        "Статус": "расходимость" if model.diverged_ else "устойчиво",
        # "MSE_val": np.nan if model.diverged_ else np.mean((y_val-model.net_input(X_check))**2),
        # "accuracy_val": np.nan if model.diverged_ else np.mean(model.predict(X_check)==y_val),
    })
print(pd.DataFrame(unit_rows).to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for j, names in enumerate([["кг, исходные", "г, исходные"],
                           ["кг, стандартизация", "г, стандартизация"]]):
    for name, style in zip(names, ["-", "--"]):
        losses = unit_models[name].losses_
        axes[j].semilogy(np.arange(1, len(losses)+1), losses, style, label=name)
    axes[j].set_xlabel("Эпоха")
    axes[j].set_ylabel("MSE, логарифмическая шкала")
    axes[j].legend()
axes[0].set_title("Без стандартизации")
axes[1].set_title("Со стандартизацией")
fig.tight_layout()
plt.show()

test_rows = []
for name, model in [("Персептрон", ppn), ("Adaline", best_model)]:
    prediction = model.predict(X_test_std)
    test_rows.append({"Модель": name, "accuracy_test": np.mean(prediction == y_test),
                      f"Ошибок из {len(y_test)}": int(np.sum(prediction != y_test))})
print(pd.DataFrame(test_rows).to_string(index=False))

xx, yy = np.meshgrid(np.linspace(-2.2, 2.2, 160), np.linspace(-2.2, 2.2, 160))
grid = np.column_stack((xx.ravel(), yy.ravel()))
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for ax, name, model, threshold in [               
    (axes[0], "Персептрон", ppn, 0.0),
    (axes[1], "Adaline", best_model, 0.5),
]:
    z = (grid @ model.w_ + model.b_).reshape(xx.shape)
    ax.contour(xx, yy, z, levels=[threshold], colors=["#657482"], linewidths=2)
    for label, marker in [(0, "o"), (1, "s")]:
        ax.scatter(X_test_std[y_test == label, 0], X_test_std[y_test == label, 1],
                   color=COLORS[label], marker=marker, label=f"Класс {label}")
    ax.set_title(name + ": тестовые объекты")
    ax.set_xlabel("Масса, стандартизована")
    ax.set_ylabel("Длина, стандартизована")
    ax.legend()
fig.tight_layout()
plt.show()
