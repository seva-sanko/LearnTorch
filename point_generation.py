import numpy as np
import sklearn
import matplotlib.pyplot as plt
import torch
from sklearn.model_selection import train_test_split
import torch.nn as nn
from tqdm.auto import tqdm

# генерируем 1200 точек, распределенных вокруг двух центров: (-2,0.5) и (3,-0.5)
X, y = sklearn.datasets.make_blobs(n_samples=1200, centers=[[-2, 0.5], [3, -0.5]], cluster_std=1, random_state=42)

# отрисовываем точки на плоскости, покрасив их в два цвета в зависимости от класса
colors = ("red", "green")
colored_y = np.zeros(y.size, dtype=str)

for i, cl in enumerate([0, 1]):
    colored_y[y == cl] = str(colors[i])

plt.figure(figsize=(10, 7))
plt.scatter(X[:, 0], X[:, 1], c=colored_y)
plt.title("Исходные данные")
plt.show()

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=200, random_state=42)


class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.fc1 = nn.Linear(2, 2)  # out_features fc1 должны быть равны in_features fc2
        self.act1 = nn.Sigmoid()  # можно заменить на nn.Tanh / nn.ReLU / ...
        self.fc2 = nn.Linear(2, 1)  # out_features fc1 должны быть равны in_features fc2
        self.act2 = nn.Sigmoid()

    def forward(self, x):
        x = self.fc1(x)
        x = self.act1(x)
        x = self.fc2(x)
        x = self.act2(x)
        return x


def train(model, X, y, criterion, optimizer, num_epoch):
    '''
    args:
        model - модель нейронной сети
        Х и у - обучающая выборка
        criterion - функция потерь, взятая из модуля 'torch.nn'
        optimizer - оптимизатор, взятый из модуля 'torch.optim'
        num_epoch - количество эпох обучения.
    '''
    model.train()
    losses = []

    # цикл по количеству эпох обучения
    for t in tqdm(range(num_epoch)):
        # Вычислим предсказания нашей модели
        y_pred = model(X)
        # Посчитаем значение функции потерь на полученном предсказании
        loss = criterion(y_pred, y)
        # Выполним подсчёт новых градиентов
        loss.backward()
        # Выполним шаг градиентного спуска
        optimizer.step()
        # Обнулим сохраненные у оптимизатора значения градиентов
        optimizer.zero_grad()

        losses.append(loss.item())

    return model, losses


# Создаем модель
model = Net()

# лосс-функция - бинарная кросс-энтропия (aka LogLoss)
criterion = torch.nn.BCELoss()
# оптимизатор — SGD (Stochastic Gradient Descent)
optimizer = torch.optim.SGD(model.parameters(), lr=1e-1)  # увеличен learning rate
# optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# Подготовка данных
X_train_tensor = torch.FloatTensor(X_train)
y_train_tensor = torch.FloatTensor(y_train).view(-1, 1)  # size [1000] > [1000, 1]

# Обучение модели
model, losses = train(model, X_train_tensor, y_train_tensor, criterion, optimizer, 50)

# Визуализация процесса обучения
plt.figure(figsize=(10, 5))
plt.plot(losses)
plt.title('Функция потерь во время обучения')
plt.xlabel('Эпоха')
plt.ylabel('Loss')
plt.show()

# Предсказание на тестовой выборке
model.eval()
with torch.no_grad():
    nn_prediction = model(torch.FloatTensor(X_test))
    nn_prediction = nn_prediction.numpy()

nn_prediction_class = (nn_prediction > 0.5).astype(int).flatten()

# Визуализация предсказаний
colors = ("red", "green")
colored_y = np.zeros(len(nn_prediction_class), dtype=str)

for i, cl in enumerate([0, 1]):
    colored_y[nn_prediction_class == cl] = str(colors[i])

plt.figure(figsize=(10, 7))
plt.scatter(X_test[:, 0], X_test[:, 1], c=colored_y)
plt.title("Предсказания модели")
plt.show()

# Оценка точности
accuracy = (nn_prediction_class == y_test).mean()
print(f"Точность модели: {accuracy:.4f}")

from matplotlib.colors import ListedColormap

plt.figure(figsize=(15,8))
eps = 0.1
xx, yy = np.meshgrid(np.linspace(np.min(X_test[:,0]) - eps, np.max(X_test[:,0]) + eps,200),
                     np.linspace(np.min(X_test[:,1]) - eps, np.max(X_test[:,1]) + eps,200))
Z = model(torch.FloatTensor(np.c_[xx.ravel(), yy.ravel()]))
Z = Z. reshape (xx.shape).detach( ).numpy()
Z = (Z>0.5).astype(int)
cmap_light = ListedColormap ( ['#FFAAAA', '#AAFFAA'] )
plt.pcolormesh(xx, yy, Z, cmap=cmap_light)

colored_y = np.zeros(y_test.size, dtype=str)
for i, cl in enumerate( [0,1]) :
    colored_y[y_test.ravel() == cl] = str(colors[i])

plt.scatter(X_test[:, 0], X_test[:, 1], c=colored_y);