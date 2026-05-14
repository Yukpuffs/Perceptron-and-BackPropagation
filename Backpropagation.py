import numpy as np
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, mean_squared_error
from sklearn.datasets import make_classification, make_regression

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


print(f"\nDatos:")
print(f"  Muestras: {datos.shape[0]}")
print(f"  Características: {datos.shape[1]}")
print(f"  Clases: {len(np.unique(etiquetas))}")
 

scaler_custom = StandardScaler()
datos_scaled = scaler_custom.fit_transform(datos)
 
modelo_custom = MLPClassifier(
    hidden_layer_sizes=(8, 4), #Layers structure
    activation='relu',
    solver='adam', # Change weights
    learning_rate_init=0.01,
    max_iter=500,
    early_stopping=True, # if there are no further changes, stop the process
    validation_fraction=0.2,
    n_iter_no_change=20,
    random_state=42,
    verbose=0
)
 
print("\n Entrenando con datos personalizados...")
modelo_custom.fit(datos_scaled, etiquetas) # Here, it performs the loss function, gradient, etc and escalating form
 
y_pred_custom = modelo_custom.predict(datos_scaled) 
acc_custom = accuracy_score(etiquetas, y_pred_custom)
 
print(f"""
  Entrenamiento completado:
  - Iteraciones: {modelo_custom.n_iter_}
  - Pérdida final: {modelo_custom.loss_:.6f} 
  - Exactitud: {acc_custom:.4f}
""") # Final lost: L=−(ylog(y^​)+(1−y)log(1−y^​))
 
print("Predicciones:")
print(f"{'Entrada':<20} {'Real':<8} {'Predicción':<15}")
print("-" * 45)
for entrada, real, pred in zip(datos, etiquetas, y_pred_custom):
    print(f"{str(entrada):<20} {real:<8} {pred:<15}")