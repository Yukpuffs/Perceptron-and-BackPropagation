import numpy as np
from sklearn.linear_model import Perceptron
from sklearn.model_selection import train_test_split


datos = np.array([ # Price-quality-aparencce
    [2, 8, 9], 
    [3, 9, 8], 
    [4, 8, 8], 
    [3, 7, 9], 
    [9, 5, 3], 
    [8, 4, 5], 
    [10, 6, 3], 
    [6, 3, 3] 
])
etiquetas = np.array([1, 1, 1, 1, 0, 0, 0, 0]) # Buy or not 

X_train, X_test, y_train, y_test = train_test_split(datos, etiquetas, test_size=0.2, random_state=42) # Take 80% for train and 20% for test and random_state choose the same numbers for the iteration

class Albumes:
    def __init__(self, aprendizaje=1, iteraciones=2000): # 

        self.modelo = Perceptron(eta0=aprendizaje, max_iter=iteraciones, random_state=42)

    def entrenar(self, X, y):

        self.modelo.fit(X, y) # randomly adjusts weights, biases and realice pondered sum (w₁x₁ + w₂x₂ + ... + wₙxₙ + b)
        self.pesos = self.modelo.coef_ # extract weights
        self.bias = self.modelo.intercept_ # extract bias

    def predecir(self, x):
        return self.modelo.predict(x) # return 0 or 1


mi_modelo = Albumes(aprendizaje=1, iteraciones=2000)
mi_modelo.entrenar(X_train, y_train)

predicciones = mi_modelo.predecir(X_test)

print(f"Predicciones: {predicciones}")
print(f"Pesos finales: {mi_modelo.pesos}")
print(f"Bias final: {mi_modelo.bias}")
