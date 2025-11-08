# -*- coding: utf-8 -*-
"""
Created on Fri Nov  7 22:35:12 2025

@author: NITRO
"""

"""Colombian Energy Market Analysis """

#librerías
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import warnings
warnings.filterwarnings('ignore')

# Configuración de estilo
plt.style.use('default')
sns.set_palette("husl")

print("Librerías importadas correctamente")


# 1.GENERAR DATOS SIMULADOS


print("Cargando datos del mercado energético...")

def generar_datos_simulados():
    fecha_rango = pd.date_range(start='2020-01-01', end='2024-12-31', freq='D')

    np.random.seed(42)
    tendencia = np.linspace(50, 80, len(fecha_rango))
    estacionalidad = 15 * np.sin(2 * np.pi * np.arange(len(fecha_rango)) / 365)
    ruido = np.random.normal(0, 10, len(fecha_rango))
    precio_colombia = tendencia + estacionalidad + ruido
    precio_colombia = np.maximum(precio_colombia, 20)

    precio_alemania = precio_colombia * 1.3 + np.random.normal(0, 5, len(fecha_rango))
    precio_eeuu = precio_colombia * 0.9 + np.random.normal(0, 8, len(fecha_rango))

    niveles_embalse = 60 + 20 * np.sin(2 * np.pi * np.arange(len(fecha_rango)) / 365) + np.random.normal(0, 5, len(fecha_rango))
    precio_gas = 3 + 1 * np.sin(2 * np.pi * np.arange(len(fecha_rango)) / 365) + np.random.normal(0, 0.5, len(fecha_rango))

    datos = pd.DataFrame({
        'Fecha': fecha_rango,
        'Precio_Colombia': precio_colombia,
        'Precio_Alemania': precio_alemania,
        'Precio_EEUU': precio_eeuu,
        'Nivel_Embalse': niveles_embalse,
        'Precio_Gas': precio_gas
    })

    return datos

df = generar_datos_simulados()
df.set_index('Fecha', inplace=True)


# 2. GRÁFICAS SOLICITADAS


# Figura 1:Serie temporal de precios spot
plt.figure(figsize=(12, 6))
plt.plot(df.index, df['Precio_Colombia'], label='Colombia', linewidth=1.5)
plt.plot(df.index, df['Precio_Alemania'], label='Alemania', linewidth=1.5)
plt.plot(df.index, df['Precio_EEUU'], label='EEUU', linewidth=1.5)
plt.title('Evolución de Precios Spot - Comparación Internacional', fontsize=14, fontweight='bold')
plt.ylabel('Precio (USD/MWh)')
plt.xlabel('Fecha')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# Figura 2:Relación precio vs nivel de embalse
plt.figure(figsize=(10, 6))
plt.scatter(df['Nivel_Embalse'], df['Precio_Colombia'], alpha=0.6, s=30, c=df['Precio_Colombia'], cmap='viridis')
plt.colorbar(label='Precio (USD/MWh)')
plt.xlabel('Nivel de Embalse (%)')
plt.ylabel('Precio Colombia (USD/MWh)')
plt.title('Relación: Precio Spot vs Nivel de Embalse', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# Figura 3:Relación precio vs precio del gas
plt.figure(figsize=(10, 6))
plt.scatter(df['Precio_Gas'], df['Precio_Colombia'], alpha=0.6, s=30, c='red')
plt.xlabel('Precio del Gas (USD/MMBtu)')
plt.ylabel('Precio Colombia (USD/MWh)')
plt.title('Relación: Precio Spot vs Costo del Gas', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# Figura 4:Comparación de volatilidad
plt.figure(figsize=(10, 6))
precios_comparativos = [df['Precio_Colombia'], df['Precio_Alemania'], df['Precio_EEUU']]
plt.boxplot(precios_comparativos, labels=['Colombia', 'Alemania', 'EEUU'])
plt.ylabel('Precio (USD/MWh)')
plt.title('Comparación de Volatilidad de Precios entre Países', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# 3. MODELO PREDICTIVO Y GRÁFICA


# Preparar datos para el modelo
df_modelo = df.copy()
df_modelo['Mes'] = df_modelo.index.month
df_modelo['Dia_Año'] = df_modelo.index.dayofyear

X = df_modelo[['Nivel_Embalse', 'Precio_Gas', 'Mes', 'Dia_Año']]
y = df_modelo['Precio_Colombia']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, shuffle=False)

modelo = LinearRegression()
modelo.fit(X_train, y_train)
y_pred = modelo.predict(X_test)

r2 = r2_score(y_test, y_pred)

# Gráfica de predicciones vs valores reales
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(y_test.index, y_test.values, label='Valores Reales', linewidth=2)
plt.plot(y_test.index, y_pred, label='Predicciones', linewidth=2, linestyle='--')
plt.title('Predicciones vs Valores Reales')
plt.xlabel('Fecha')
plt.ylabel('Precio (USD/MWh)')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.scatter(y_test, y_pred, alpha=0.6)
min_val = min(y_test.min(), y_pred.min())
max_val = max(y_test.max(), y_pred.max())
plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2)
plt.xlabel('Valores Reales')
plt.ylabel('Predicciones')
plt.title(f'Dispersión: R² = {r2:.4f}')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

print("Todas las gráficas generadas correctamente")