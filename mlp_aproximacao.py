import numpy as np
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPRegressor

# Gerar dados da função seno
X = np.linspace(0, 2 * np.pi, 100).reshape(-1, 1)
y = np.sin(X).ravel()

# Treinar MLP para aproximação funcional
gmlp = MLPRegressor(hidden_layer_sizes=(20,), max_iter=2000, random_state=42)
gmlp.fit(X, y)

# Predição
y_pred = gmlp.predict(X)

# Visualização
plt.plot(X, y, label='Função original (sin(x))')
plt.plot(X, y_pred, label='MLP Aproximação', linestyle='--')
plt.xlabel('x')
plt.ylabel('y')
plt.title('Aproximação funcional com MLP')
plt.legend()
plt.show()
