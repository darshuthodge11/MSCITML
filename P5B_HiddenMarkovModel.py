import numpy as np
A = np.array([[0.7, 0.3], [0.4, 0.6]])
B = np.array([[0.9, 0.1], [0.2, 0.8]])
pi = np.array([0.6, 0.4])
O = [0, 0, 1, 1, 0]

V = np.zeros((2, len(O)))
P = np.zeros((2, len(O)), dtype=int) V[:, 0] = pi * B[:, O[0]]

for t in range(1, len(O)):
for s in range(2):
p = V[:, t-1] * A[:, s]
P[s, t] = np.argmax(p) V[s, t] = max(p) * B[s, O[t]]
S = [int(np.argmax(V[:, -1]))]
for t in range(len(O)-1, 0, -1):
S.insert(0, int(P[S[0], t]))
print("Hidden States:", S)
print("Probability:", V.max(axis=0)[-1])
