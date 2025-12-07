# Laboratorio 2 APO III - Predicción de Deserción de Clientes en Telecomunicaciones

## 📋 Descripción del Proyecto

Este proyecto analiza datos de clientes de una empresa de telecomunicaciones para predecir la deserción de clientes (customer churn). El análisis completo se desarrolla en tres pasos fundamentales: integración y fusión de múltiples fuentes de datos, preprocesamiento exhaustivo y modelado predictivo con tres algoritmos de machine learning.

## 🎯 Objetivos

- **Integración de datos**: Fusionar múltiples archivos CSV de información de clientes usando claves apropiadas
- **Limpieza de datos**: Manejar valores nulos, estandarizar formatos y eliminar redundancias
- **Análisis exploratorio**: Comprender las características que influyen en la deserción
- **Modelado predictivo**: Desarrollar y comparar tres modelos de clasificación
- **Evaluación**: Identificar el modelo más adecuado según métricas de negocio

## 📁 Estructura del Proyecto

```
Lab2/
├── Lab2APO3_FINAL_FINAL.ipynb    # Notebook principal con todo el análisis
├── README.md                      # Este archivo
├── Telco_customer_churn.csv      # Archivo principal (requerido)
├── CustomerChurn.csv             # Archivo secundario
├── Telco_customer_churn_demographics.csv
├── Telco_customer_churn_location.csv
├── Telco_customer_churn_population.csv
├── Telco_customer_churn_services.csv
├── Telco_customer_churn_status.csv
└── data/                          # Carpeta generada con resultados
    ├── Telecom_Customer_Churn_Complete.csv
    └── Telecom_Customer_Churn_Processed.csv
```

## 🔧 Tecnologías y Librerías Utilizadas

### Lenguaje
- **Python 3.x**

### Librerías Principales
```python
# Manipulación de datos
import pandas as pd
import numpy as np

# Visualización
import matplotlib.pyplot as plt
import seaborn as sns

# Machine Learning
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.model_selection import cross_validate, cross_val_predict
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier, plot_tree

# Métricas
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.metrics import roc_curve, roc_auc_score
from sklearn import metrics
```

## 📊 Paso 1: Integración y Fusión de Datos

### Proceso de Integración

1. **Carga del archivo principal**: `Telco_customer_churn.csv`
   - Normalización de la columna identificadora a `Customer ID`
   - Verificación de unicidad (7043 filas iniciales)

2. **Fusión de archivos secundarios**:
   - CustomerChurn.csv
   - Telco_customer_churn_demographics.csv
   - Telco_customer_churn_location.csv
   - Telco_customer_churn_population.csv
   - Telco_customer_churn_services.csv
   - Telco_customer_churn_status.csv

3. **Estrategia de fusión**:
   - **Clave primaria**: `Customer ID` (cuando está disponible)
   - **Clave secundaria**: `Zip Code` (cuando Customer ID no está disponible)
   - **Tipo de fusión**: LEFT JOIN (preserva todas las filas del archivo principal)

4. **Manejo de colisiones**:
   - Uso de sufijos informativos para columnas duplicadas
   - Identificación y eliminación sistemática de redundancias

### Controles de Calidad Implementados

✅ Verificación de unicidad de `Customer ID`  
✅ Comparación de número de filas antes/después de fusiones  
✅ Detección de claves duplicadas en archivos secundarios  
✅ Análisis de porcentaje de no-match por archivo  
✅ Inspección visual de primeras 10 filas  

**Resultado**: Dataset integrado con 7043 filas preservadas guardado en `data/Telecom_Customer_Churn_Complete.csv`

## 🧹 Paso 2: Preprocesamiento y Limpieza de Datos

### 2.1 Tratamiento de Valores Nulos

| Columna | Estrategia | Justificación |
|---------|-----------|---------------|
| `Churn Category` | `"Not Applicable"` | Solo disponible para clientes que desertaron |
| `Churn Reason` | `"Not Applicable"` | Solo disponible para clientes que desertaron |
| `Offer` | Moda | Método estadístico robusto |
| `Internet Type` | Moda | Método estadístico robusto |

### 2.2 Conversión de Tipos de Datos

- **Total Charges**: `object` → `float64`
  - Conversión con `pd.to_numeric(errors='coerce')`
  - Imputación de NaN resultantes con `0.0`

- **Population**: `string` → `int`
  - Eliminación de comas separadoras
  - Conversión directa a entero

### 2.3 Estandarización de Valores Categóricos

```python
# Estandarización de servicios
No internet service → No (6 columnas)
No phone service → No (columna Multiple Lines)
```

### 2.4 Ingeniería de Características

**Tenure Groups**: Agrupación de `Tenure Months` en 5 categorías
- 0–12 Month
- 12–24 Month  
- 24–48 Months
- 48–60 Month
- \>60 Month

### 2.5 Codificación de Variables

#### Codificación Binaria (0/1)
- **Gender**: Female=1, Male=0
- **Columnas Yes/No**: Yes=1, No=0

#### One-Hot Encoding
Variables categóricas con cardinalidad ≤ 15:
- Internet Service
- Contract
- Payment Method
- Tenure Group
- Y otras...

### 2.6 Eliminación de Columnas

#### Por Irrelevancia o Data Leakage
```python
[
    'Customer ID', 'Count', 'Country', 'State', 'Lat Long',
    'City', 'Zip Code', 'Location ID', 'Tenure Months',
    'Churn Reason', 'Churn Label', 'Churn Score', 
    'Churn Category_*', 'Customer Status_*'
]
```

#### Por Alta Correlación (>0.75)
```python
[
    'Married',  # correlación 1.0 con Partner
    'Device Protection Plan',  # correlación 1.0 con Device Protection
    'Premium Tech Support',  # correlación 1.0 con Tech Support
    'Referred a Friend',  # correlación 0.95 con Partner
    'Total Charges',  # correlación 0.97 con Total Revenue
    'Number of Dependents',  # correlación 0.89 con Dependents
    'Monthly Charges',  # correlación 0.79 con Internet Service_Fiber optic
    'Total Long Distance Charges'  # correlación 0.78 con Total Revenue
]
```

### 2.7 Normalización de Nombres de Columnas

Transformaciones aplicadas:
- Espacios → guiones bajos (`_`)
- Todo a minúsculas
- Eliminación de paréntesis `()` y caracteres especiales
- Ejemplo: `Payment Method_Credit card (automatic)` → `payment_method_credit_card__automatic`

**Resultado**: Dataset procesado con 46 columnas guardado en `data/Telecom_Customer_Churn_Processed.csv`

## 📈 Análisis Exploratorio de Datos (EDA)

### Balance de Clases

| Clase | Porcentaje | Observación |
|-------|-----------|-------------|
| No Churn (0) | ~73.5% | Clase mayoritaria |
| Churn (1) | ~26.5% | Desbalance moderado |

### Hallazgos Clave

1. **Senior Citizens**: Mayor tasa de deserción que clientes regulares
2. **Internet Service (Fiber Optic)**: Correlación positiva con churn (0.31)
3. **Contract Type**: Contratos de 2 años muestran menor churn
4. **Satisfaction Score**: Correlación inversa con churn
5. **Total Revenue**: Correlación negativa (-0.22) con churn

### Visualizaciones Generadas

- ✅ Histogramas de todas las variables numéricas
- ✅ Gráficos de barras para variables categóricas por churn
- ✅ Matriz de correlación (heatmap)
- ✅ Boxplot de Satisfaction Score vs Churn
- ✅ Análisis de distribución de Tenure Groups

## 🤖 Paso 3: Modelado Predictivo

### 3.1 Selección de Variables

**Variable Objetivo**: `churn_value` (1 = Desertó, 0 = No desertó)

**Variables Predictoras**: 19 variables seleccionadas por correlación > 0.22 con el target:
- internet_service_fiber_optic
- contract_one_year, contract_two_year
- tenure_group (4 categorías)
- total_revenue
- satisfaction_score
- Y 12 variables adicionales...

### 3.2 División de Datos

```python
X_train, X_test, y_train, y_test = train_test_split(X, y, 
                                                      test_size=0.2, 
                                                      random_state=42)
```

- **Training Set**: 5,634 muestras
  - Positives: ~1,500 (26.6%)
  - Negatives: ~4,134 (73.4%)
  
- **Test Set**: 1,409 muestras
  - Positives: ~369 (26.2%)
  - Negatives: ~1,040 (73.8%)

### 3.3 Validación Cruzada

**Configuración**:
- **Método**: Stratified K-Fold
- **K**: 5 pliegues
- **Shuffle**: True
- **Random State**: 42
- **Justificación**: Preserva la proporción de clases en cada pliegue, crucial para datos desbalanceados

### 3.4 Modelos Implementados

#### 1️⃣ Regresión Logística

**Configuración**:
```python
GridSearchCV:
  - C: [0.01, 0.1, 1, 10, 100]
  - penalty: ['l2']
  - solver: ['liblinear']
  - class_weight: [None, 'balanced']
  - scoring: 'f1'
  - cv: StratifiedKFold(5)
```

**Mejores Hiperparámetros**:
- C: 10
- class_weight: 'balanced'

**Resultados (Test Set)**:
| Métrica | Valor |
|---------|-------|
| Accuracy | 0.9489 |
| Precision | 0.9432 |
| Recall | 0.8725 |
| F1 Score | 0.9432 |
| Specificity | 0.9792 |
| ROC-AUC | 0.9869 |

**Matriz de Confusión**:
```
TN: 989  |  FP: 20
FN: 50   |  TP: 350
```

**Interpretación**:
- Excelente capacidad discriminatoria (AUC ~0.99)
- Alta precisión (94.3%): minimiza falsos positivos
- Buen recall (87.3%): captura mayoría de churners
- Modelo interpretable y eficiente computacionalmente

#### 2️⃣ Random Forest

**Configuración**:
```python
RandomForestClassifier:
  - n_estimators: 300
  - max_depth: 12
  - min_samples_leaf: 5
  - min_samples_split: 10
  - max_features: 'sqrt'
  - class_weight: 'balanced'
  - random_state: 42
```

**Resultados (5-Fold CV / Out-of-Fold)**:
| Métrica | Media ± Std | OOF |
|---------|------------|-----|
| Accuracy | 0.9416 ± 0.0125 | - |
| Precision | 0.8690 ± 0.0193 | 0.8686 |
| Recall | 0.9192 ± 0.0117 | 0.9192 |
| F1 Score | 0.8933 ± 0.0124 | 0.8932 |
| ROC-AUC | 0.9877 ± 0.0021 | 0.9878 |

**Matriz de Confusión (OOF)**:
```
TN: 4914  |  FP: 260
FN: 151   |  TP: 1718
```

**Interpretación**:
- **Mejor recall** de los tres modelos (91.9%)
- Excelente para minimizar falsos negativos
- Captura relaciones no lineales complejas
- Proporciona importancia de características
- Robusto frente a sobreajuste

#### 3️⃣ Árbol de Decisión

**Configuración (Búsqueda de Hiperparámetros)**:
```python
GridSearchCV:
  - max_depth: [1-10]
  - max_features: [1-19]
  - ccp_alpha: [0.0-0.1]
  - scoring: 'accuracy'
  - cv: StratifiedKFold(5)
```

**Mejores Hiperparámetros**:
- max_depth: 7
- ccp_alpha: 0.0
- max_features: 19

**Resultados (Test Set Optimizado)**:
| Métrica | Valor |
|---------|-------|
| Accuracy | 0.9496 |
| Precision | 0.9532 |
| Recall | 0.8650 |
| F1 Score | 0.9532 |
| Specificity | 0.9832 |

**Matriz de Confusión**:
```
TN: 989  |  FP: 20
FN: 54   |  TP: 346
```

**Interpretación**:
- **Mejor precision** de los tres modelos (95.3%)
- Excelente para minimizar falsos positivos
- Altamente interpretable (visualización de árbol)
- Menor recall que Random Forest
- Útil para entender reglas de decisión

### 3.5 Comparación de Modelos

| Métrica | Regresión Logística | Random Forest | Árbol de Decisión |
|---------|---------------------|---------------|-------------------|
| **Accuracy** | 0.9489 | 0.9416 | 0.9496 |
| **Precision** | 0.9432 | 0.8690 | **0.9532** |
| **Recall** | 0.8725 | **0.9192** | 0.8650 |
| **F1 Score** | 0.9432 | 0.8933 | **0.9532** |
| **Specificity** | 0.9792 | - | **0.9832** |
| **ROC-AUC** | 0.9869 | **0.9878** | - |

### 🏆 Modelo Recomendado: **Random Forest**

**Justificación**:

1. **Mejor Recall (91.92%)**: 
   - Identifica más churners que otros modelos
   - Minimiza falsos negativos (clientes en riesgo no detectados)

2. **ROC-AUC Excepcional (0.9878)**:
   - Capacidad discriminatoria prácticamente perfecta
   - Funcionamiento robusto en diferentes umbrales

3. **Balance Riesgo-Beneficio**:
   - En churn, perder un cliente (FN) es más costoso que ofrecer incentivo innecesario (FP)
   - El alto recall de RF minimiza pérdida de clientes

4. **Ventajas Técnicas**:
   - Captura interacciones no lineales complejas
   - Robusto ante sobreajuste
   - Maneja bien el desbalance de clases
   - Proporciona importancia de características

**Casos de Uso Alternativos**:
- **Árbol de Decisión**: Si la interpretabilidad es crítica y se prefiere minimizar falsos positivos
- **Regresión Logística**: Como baseline o cuando se requiere máxima velocidad de inferencia

## 📊 Visualizaciones Generadas

El notebook genera automáticamente:

- ✅ `class_balance.png` - Balance de clases
- ✅ `Gender_distribution.png` - Distribución por género
- ✅ `Senior_Citizen_distribution.png` - Análisis de senior citizens
- ✅ `Internet_Service_*_distribution.png` - Análisis de servicios
- ✅ `Contract_*_distribution.png` - Análisis de contratos
- ✅ `Tenure_Group_*_distribution.png` - Grupos de permanencia
- ✅ `senior_churn_rate.png` - Tasa de churn en seniors
- ✅ `satisfaction_score_churn.png` - Satisfacción vs Churn
- ✅ `correlation_matrix.png` - Matriz de correlación completa
- ✅ Matrices de confusión para cada modelo
- ✅ Curvas ROC para cada modelo
- ✅ Árbol de decisión visualizado

## 🚀 Cómo Ejecutar el Proyecto

### Prerrequisitos

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

### Pasos

1. **Clonar o descargar el repositorio**
```bash
git clone <repository-url>
cd Lab2/Repo
```

2. **Verificar archivos CSV requeridos**
Asegurarse de tener en el directorio:
- Telco_customer_churn.csv
- CustomerChurn.csv
- Telco_customer_churn_demographics.csv
- Telco_customer_churn_location.csv
- Telco_customer_churn_population.csv
- Telco_customer_churn_services.csv
- Telco_customer_churn_status.csv

3. **Abrir el notebook**
```bash
jupyter notebook Lab2APO3_FINAL_FINAL.ipynb
```

4. **Ejecutar todas las celdas**
   - `Cell > Run All` o `Kernel > Restart & Run All`
   - El proceso completo tarda aproximadamente 5-10 minutos

5. **Revisar resultados**
   - Archivos generados en carpeta `data/`
   - Visualizaciones mostradas en el notebook
   - Métricas impresas en la salida de las celdas

## 📝 Resultados y Outputs

### Archivos Generados

1. **data/Telecom_Customer_Churn_Complete.csv** (Paso 1)
   - Dataset fusionado de todos los archivos
   - 7043 filas × ~65 columnas

2. **data/Telecom_Customer_Churn_Processed.csv** (Paso 2)
   - Dataset limpio y procesado
   - 7043 filas × 46 columnas
   - Listo para modelado

3. **Imágenes PNG** (Paso 2)
   - Gráficos de distribuciones
   - Matrices de correlación
   - Visualizaciones de modelos

### Logs de Ejecución

El notebook imprime información detallada en cada paso:
- ✅ Confirmaciones de carga y fusión de archivos
- ✅ Conteos de valores nulos
- ✅ Dimensiones de dataframes
- ✅ Métricas de modelos
- ✅ Matrices de confusión
- ✅ Reportes de clasificación

## 🔍 Limitaciones y Mejoras Futuras

### Limitaciones Identificadas

1. **Desbalance de Clases**: 
   - Dataset con ~73.5% no-churn vs ~26.5% churn
   - Mitigado con `class_weight='balanced'` y validación estratificada

2. **Variables de Alta Cardinalidad**: 
   - City y Zip Code eliminadas (explosión de dimensionalidad en OHE)

3. **Data Leakage Potencial**: 
   - Eliminación agresiva de variables relacionadas con churn

4. **Interpretabilidad vs Performance**: 
   - Random Forest (mejor performance) menos interpretable que Árbol de Decisión

### Mejoras Propuestas

#### 1. Manejo Avanzado del Desbalance
```python
# SMOTE para sobremuestreo sintético
from imblearn.over_sampling import SMOTE
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
```

#### 2. Ingeniería de Características Adicional
- Ratios: `total_revenue / tenure_months` (ARPU - Average Revenue Per User)
- Interacciones: `fiber_optic * monthly_charges`
- Agregaciones temporales si hay datos de series de tiempo

#### 3. Optimización de Hiperparámetros Bayesiana
```python
from skopt import BayesSearchCV
# Búsqueda más eficiente que GridSearch
```

#### 4. Modelos Adicionales
- **XGBoost / LightGBM**: Gradient Boosting optimizado
- **SVM con kernel RBF**: Para relaciones no lineales
- **Redes Neuronales**: Si el dataset crece significativamente
- **Stacking Ensemble**: Combinar LR + RF + XGBoost

#### 5. Calibración de Probabilidades
```python
from sklearn.calibration import CalibratedClassifierCV
# Para obtener probabilidades mejor calibradas
```

#### 6. Análisis de Costos
```python
# Definir matriz de costos explícita
cost_matrix = {
    'FP': 50,   # Costo de incentivo innecesario
    'FN': 200,  # Costo de perder un cliente
    'TP': -30,  # Beneficio de retener con incentivo
    'TN': 0     # Sin costo
}
```

#### 7. Feature Importance Detallado
```python
# Análisis SHAP para interpretabilidad de Random Forest
import shap
explainer = shap.TreeExplainer(rf_model)
shap_values = explainer.shap_values(X_test)
shap.summary_plot(shap_values, X_test)
```

#### 8. Análisis de Umbrales
```python
# Optimizar threshold de clasificación según costos de negocio
from sklearn.metrics import precision_recall_curve
precision, recall, thresholds = precision_recall_curve(y_test, y_proba[:, 1])
# Seleccionar threshold que maximice ROI
```

## 👥 Autores y Contribuciones

- **Curso**: APO III - Séptimo Semestre
- **Institución**: [Tu Universidad]
- **Fecha**: Diciembre 2024

## 📚 Referencias

### Datasets
- IBM Telco Customer Churn Dataset

### Librerías y Frameworks
- [Pandas Documentation](https://pandas.pydata.org/docs/)
- [Scikit-Learn User Guide](https://scikit-learn.org/stable/user_guide.html)
- [Seaborn Tutorial](https://seaborn.pydata.org/tutorial.html)

### Papers y Artículos
- Breiman, L. (2001). Random Forests. Machine Learning, 45(1), 5-32.
- Hastie, T., Tibshirani, R., & Friedman, J. (2009). The Elements of Statistical Learning.

## 📄 Licencia

Este proyecto es material académico para el curso APO III. Uso educativo únicamente.

---

## 💡 Notas Adicionales

### Tiempo de Ejecución Estimado
- **Paso 1 (Fusión)**: ~30 segundos
- **Paso 2 (Preprocesamiento)**: ~1 minuto
- **Paso 3 (Modelado)**:
  - Regresión Logística con GridSearch: ~2 minutos
  - Random Forest con CV: ~3-5 minutos
  - Árbol de Decisión con GridSearch: ~2-3 minutos
- **Total**: ~10-15 minutos en hardware moderno

### Requisitos de Hardware
- **RAM**: Mínimo 4GB (recomendado 8GB)
- **CPU**: Cualquier procesador moderno (multi-core acelera Random Forest)
- **Almacenamiento**: ~50MB para archivos CSV y outputs

### Troubleshooting

**Problema**: `FileNotFoundError` al cargar CSVs
```python
# Solución: Verificar rutas y directorio de trabajo
import os
print(os.getcwd())  # Imprimir directorio actual
os.chdir('ruta/correcta')  # Cambiar si es necesario
```

**Problema**: `MemoryError` con Random Forest
```python
# Solución: Reducir n_estimators o usar sample_weight
rf = RandomForestClassifier(n_estimators=100, n_jobs=2)  # Menos árboles y cores
```

**Problema**: GridSearchCV muy lento
```python
# Solución: Reducir grid o usar RandomizedSearchCV
from sklearn.model_selection import RandomizedSearchCV
search = RandomizedSearchCV(estimator, param_distributions, n_iter=10)
```


