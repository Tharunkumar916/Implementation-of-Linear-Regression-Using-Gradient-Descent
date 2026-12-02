# Implementation-of-Linear-Regression-Using-Gradient-Descent

## AIM:
To write a program to predict the profit of a city using the linear regression model with gradient descent.

## Equipments Required:
1. Hardware – PCs
2. Anaconda – Python 3.7 Installation / Jupyter notebook

## Algorithm
1. Load the dataset and select R&D Spend and Profit variables.
2. Initialize theta values and compute the initial cost function.
3. Apply gradient descent to update theta and minimize error.
4. Plot the cost graph and regression line for prediction.

## Program:
```
/*
Program to implement the linear regression using gradient descent.
Developed by: Tharun Kumar V
RegisterNumber: 212224240173
*/
```
```
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)
m = 50
x_data = np.random.uniform(0, 165000, m)
y_data = 49000 + 0.855 * x_data + np.random.normal(0, 8000, m)

x_mean, x_std = x_data.mean(), x_data.std()
x_scaled = (x_data - x_mean) / x_std

X = np.append(np.ones((m, 1)), x_scaled.reshape(m, 1), axis=1)
y = y_data.reshape(m, 1)
theta = np.zeros((2, 1))

def computecost(x, y, theta):
    m = len(y)
    return (1 / (2 * m)) * np.sum((x.dot(theta) - y) ** 2)

def gradientDescent(x, y, theta, alpha, num_iters):
    m = len(y)
    hist = []
    for _ in range(num_iters):
        theta = theta - alpha * (1 / m) * x.T.dot(x.dot(theta) - y)
        hist.append(computecost(x, y, theta))
    return theta, hist

theta, j_history = gradientDescent(X, y, theta, 0.01, 1500)

intercept = theta[0, 0] - theta[1, 0] * x_mean / x_std
slope = theta[1, 0] / x_std
print(f"Initial Cost = {j_history[0]:.2f}")
print(f"h(x) = {intercept:.2f} + {slope:.6f} x")

plt.figure()
plt.scatter(x_data, y_data)
plt.xlabel("R&D Spend")
plt.ylabel("Profit")
plt.title("Profit Prediction")
plt.show()

plt.figure()
plt.plot(j_history)
plt.xlabel("Iterations")
plt.ylabel("Cost J(theta)")
plt.title("Cost Function using Gradient Descent")
plt.show()

plt.figure()
plt.scatter(x_data, y_data)

x_value = np.linspace(x_data.min(), x_data.max(), 100)
y_value = intercept + slope * x_value
plt.plot(x_value, y_value, color='red')

plt.xlabel("R&D Spend")
plt.ylabel("Profit")
plt.title("Profit Prediction")
plt.show()

```


## Output:
<img width="612" height="496" alt="image" src="https://github.com/user-attachments/assets/abc0820b-f8c3-4773-a257-6a708da86010" />
<img width="572" height="462" alt="image" src="https://github.com/user-attachments/assets/0771561d-c706-411d-b979-6103c57f8efe" />
<img width="612" height="455" alt="image" src="https://github.com/user-attachments/assets/f9b8bbff-ebc0-4ec7-a56d-8ff0553ba881" />



## Result:
Thus the program to implement the linear regression using gradient descent is written and verified using python programming.
