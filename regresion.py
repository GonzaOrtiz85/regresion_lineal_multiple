import pandas as pd
import matplotlib.pyplot as plt
#from sklearn.model_selection import train_test_split   # lo importo más abajo para que se note la distracción
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Cargo dataset
df = pd.read_csv("dataset_regresion_multiple.csv", sep=";")

# Variables independientes y dependiente
X = df[["edad", "horas_ejercicio", "peso", "estres", "ingresos", "horas_tv"]]
y = df["presion_arterial"]

# Me olvido de escalar datos (error común en regresiones con ingresos tan grandes)
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0) # uso 25% en lugar de 20%

# Entreno el modelo
modelo = LinearRegression()
modelo.fit(X_train, y_train)

# Predigo
y_pred = modelo.predict(X_test)

# Métricas
print("Coeficientes:", modelo.coef_)
print("Intercepto:", modelo.intercept_)
print("R²:", r2_score(y_test, y_pred))
print("Error cuadrático medio:", mean_squared_error(y_test, y_pred))  # no saco raíz cuadrada (RMSE)

# Gráfico simple
plt.scatter(y_test, y_pred, color="red")
plt.xlabel("Valores reales")
plt.ylabel("Predicciones")
plt.title("Regresión lineal múltiple")
plt.show()
