import torch
import numpy as np
import torch.nn as nn

x_list = [1., 2., 3.]
x_tensor = torch.tensor(x_list)
print(x_tensor)

zeros_tensor = torch.zeros(2, 3)
print(zeros_tensor)

ones_tensor = torch.ones(4)
print(ones_tensor)

eye_tensor = torch.eye(6)
print(eye_tensor)

x_tensor = torch.tensor([
    [1,2],
    [3,4]
])

y_tensor = torch.tensor([
    [-10,3],
    [5,-4]
])

print(x_tensor + y_tensor)
print(x_tensor @ y_tensor)

c = torch.cat([x_tensor, y_tensor], dim=0)
print(c)

x_numpy = x_tensor.numpy()
print(x_numpy)

print(x_tensor.tolist())

x_tensor = torch.tensor([3])
print(x_tensor.item())


m = 3
n = 5
linear_layer = torch.nn.Linear(n, m, bias=True)
print(linear_layer)
print(linear_layer.weight)
print(linear_layer.bias)

activation = nn.Tanh()
print(activation(x_tensor))

random_input = torch.rand(5)
x = linear_layer(random_input)
output = activation(x)
print(output)

