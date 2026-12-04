import numpy as np
from sklearn.neural_network import MLPClassifier

real = np.random.normal(5, 1, (100, 1))
fake = np.random.normal(0, 1, (100, 1))

X = np.vstack([real, fake])
y = np.array([1]*100 + [0]*100)
D = MLPClassifier(hidden_layer_sizes=(10,), max_iter=500).fit(X, y) G = np.random.normal(0, 1, (5, 1))
print("Generated Samples:", G.ravel()) print("Discriminator Output:", D.predict(G))
