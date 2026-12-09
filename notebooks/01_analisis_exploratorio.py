
# ==========================================
# PROYECTO MACHINE LEARNING
# Predicción de productos defectuosos
# ==========================================

# 1. Importar las librerías
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 2. Cargar el conjunto de datos
df = pd.read_excel("data/DataSet4.xlsx")

# 3. Mostrar información general
print("========== INFORMACIÓN DEL DATASET ==========")
print("Cantidad de registros:", df.shape[0])
print("Cantidad de columnas:", df.shape[1])

print("\n========== PRIMEROS 5 REGISTROS ==========")
print(df.head())

print("\n========== INFORMACIÓN DE LAS COLUMNAS ==========")
df.info()

print("\n========== DISTRIBUCIÓN DE PRODUCTOS ==========")
print(df["producto_defectuoso"].value_counts())


# ==========================================
# 4. GRAFICO DE PRODUCTOS DEFECTUOSOS
# ==========================================

plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="producto_defectuoso"
)

plt.title("Cantidad de productos defectuosos y no defectuosos")
plt.xlabel("Producto defectuoso (0 = No, 1 = Sí)")
plt.ylabel("Cantidad de productos")

plt.xticks([0, 1], ["No defectuoso", "Defectuoso"])

plt.tight_layout()
plt.savefig("reports/graficos/grafico_productos.png")
plt.show()


# ==========================================
# 5. DISTRIBUCION DE TEMPERATURAS
# ==========================================

plt.figure(figsize=(8, 5))

sns.histplot(
    data=df,
    x="temperatura_c",
    bins=30,
    kde=True
)

plt.title("Distribución de temperaturas en la producción")
plt.xlabel("Temperatura (°C)")
plt.ylabel("Frecuencia")

plt.tight_layout()
plt.savefig("reports/graficos/grafico_temperaturas.png")
plt.show()



# ==========================================
# 6. COMPARACION DE TEMPERATURAS POR DEFECTO
# ==========================================

plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x="producto_defectuoso",
    y="temperatura_c"
)

plt.title("Temperatura según el estado del producto")
plt.xlabel("Producto defectuoso (0 = No, 1 = Sí)")
plt.ylabel("Temperatura (°C)")

plt.xticks([0, 1], ["No defectuoso", "Defectuoso"])

plt.tight_layout()
plt.savefig("reports/graficos/comparacion_temperaturas.png")
plt.show()




# ==========================================
# 7. MATRIZ DE CORRELACION
# ==========================================

# Seleccionar solamente las columnas numericas
datos_numericos = df.select_dtypes(include=["number"])

# Calcular las correlaciones
correlacion = datos_numericos.corr()

# Crear el grafico
plt.figure(figsize=(10, 7))

sns.heatmap(
    correlacion,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)

plt.title("Matriz de correlación de variables")
plt.tight_layout()

plt.savefig("reports/graficos/matriz_correlacion.png")
plt.show()
