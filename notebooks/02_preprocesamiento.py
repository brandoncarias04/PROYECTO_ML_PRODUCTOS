
# ==========================================
# PROYECTO MACHINE LEARNING
# PREPROCESAMIENTO DE DATOS
# Predicción de productos defectuosos
# ==========================================

# 1. Importar librerías
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE

# 2. Cargar el dataset
df = pd.read_excel("data/DataSet4.xlsx")

# 3. Separar variables predictoras y objetivo
X = df.drop("producto_defectuoso", axis=1)
y = df["producto_defectuoso"]

# 4. Mostrar información
print("========== VARIABLES PREDICTORAS (X) ==========")
print("Cantidad de registros:", X.shape[0])
print("Cantidad de variables:", X.shape[1])
print(X.head())

print("\n========== VARIABLE OBJETIVO (y) ==========")
print(y.value_counts())

print("\n========== VARIABLES CATEGORICAS ==========")
print(X.select_dtypes(include=["object", "str"]).columns.tolist())

print("\n========== VARIABLES NUMERICAS ==========")
print(X.select_dtypes(include=["number"]).columns.tolist())




# ==========================================
# 5. CONVERSION DE VARIABLES CATEGORICAS
# ==========================================

# Convertir las variables de texto en columnas numericas
X_codificado = pd.get_dummies(
    X,
    columns=["linea_produccion", "turno", "experiencia_operador"],
    dtype=int
)

print("\n========== DATOS DESPUES DE LA CODIFICACION ==========")
print("Cantidad de columnas:", X_codificado.shape[1])
print(X_codificado.head())

print("\n========== NOMBRES DE LAS NUEVAS COLUMNAS ==========")
print(X_codificado.columns.tolist())



# ==========================================
# 6. DIVISION DE DATOS: ENTRENAMIENTO Y PRUEBA
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X_codificado,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\n========== DIVISION DE LOS DATOS ==========")

print("Datos para entrenamiento:", X_train.shape)
print("Datos para prueba:", X_test.shape)

print("\nDistribucion de entrenamiento:")
print(y_train.value_counts())

print("\nDistribucion de prueba:")
print(y_test.value_counts())



# ==========================================
# 7. ESCALAMIENTO DE VARIABLES
# ==========================================

# Crear el escalador
escalador = StandardScaler()

# Aprender las escalas usando solamente entrenamiento
X_train_escalado = escalador.fit_transform(X_train)

# Aplicar las mismas escalas a los datos de prueba
X_test_escalado = escalador.transform(X_test)

# Convertir nuevamente a DataFrame
X_train_escalado = pd.DataFrame(
    X_train_escalado,
    columns=X_train.columns,
    index=X_train.index
)

X_test_escalado = pd.DataFrame(
    X_test_escalado,
    columns=X_test.columns,
    index=X_test.index
)

print("\n========== ESCALAMIENTO DE VARIABLES ==========")
print("Datos de entrenamiento:", X_train_escalado.shape)
print("Datos de prueba:", X_test_escalado.shape)

print("\nPrimeros 5 registros escalados:")
print(X_train_escalado.head())

print("\nPromedio de las variables escaladas:")
print(X_train_escalado.mean().round(2))



# ==========================================
# 8. BALANCEO DE CLASES CON SMOTE
# ==========================================

# Crear el método SMOTE
smote = SMOTE(random_state=42)

# Aplicar SMOTE solamente a los datos de entrenamiento
X_train_balanceado, y_train_balanceado = smote.fit_resample(
    X_train_escalado,
    y_train
)

print("\n========== BALANCEO CON SMOTE ==========")

print("Distribucion original:")
print(y_train.value_counts())

print("\nDistribucion despues de SMOTE:")
print(y_train_balanceado.value_counts())

print("\nCantidad de registros antes:", len(y_train))
print("Cantidad de registros despues:", len(y_train_balanceado))
