# Cnn_sign_Language_regularization

**Evaluación:** EFT · TLY1102 Técnicas Avanzadas de Machine Learning I

**Docente:** Jazna Meza

**Integrantes:** Rodrigo Aedo · Benjamin Figueroa · Martina López

Sistema de clasificación de las letras del alfabeto de lengua de señas americana (ASL) a partir de imágenes en escala de grises. Compara un perceptrón multicapa (MLP), usado como referencia, con una red convolucional (CNN) con técnicas de regularización, y evalúa su comportamiento tanto en el conjunto de prueba del dataset como en fotografías reales tomadas por el equipo.

---

## Tabla de contenidos

1. [Problema de negocio](#1-problema-de-negocio)
2. [Objetivos](#2-objetivos)
3. [KPIs](#3-kpis)
4. [Fuentes de datos](#4-fuentes-de-datos)
5. [Variante propia del problema](#5-variante-propia-del-problema)
6. [Preparación y análisis exploratorio (EDA)](#6-preparación-y-análisis-exploratorio-eda)
7. [Metodología CRISP-DM](#7-metodología-crisp-dm)
8. [Modelos](#8-modelos)
9. [Optimización y regularización](#9-optimización-y-regularización)
10. [Evaluación de resultados](#10-evaluación-de-resultados)
11. [Conclusiones, limitaciones y recomendaciones](#11-conclusiones-limitaciones-y-recomendaciones)
12. [Estructura del proyecto](#12-estructura-del-proyecto)
13. [Cómo reproducir el proyecto](#13-cómo-reproducir-el-proyecto)

---

## 1. Problema de negocio

Las personas sordas o con discapacidad auditiva suelen comunicarse con lengua de señas, y quienes no la conocen tienen dificultades para entenderlas. Un sistema que reconozca automáticamente letras del alfabeto ASL a partir de una imagen de la mano puede servir de base para herramientas de apoyo a la comunicación, de aprendizaje del alfabeto y de accesibilidad.

Este proyecto desarrolla un prototipo que recibe una imagen de una seña estática y entrega la letra predicha. No es un producto en producción: su objetivo es evaluar qué tan viable es el enfoque y cuáles son sus límites.

## 2. Objetivos

**Objetivo general:** desarrollar, optimizar y evaluar modelos de Deep Learning para clasificar señas del alfabeto ASL, comparando un MLP y una CNN regularizada, y seleccionar el mejor según evidencia experimental.

**Objetivos específicos:**

- Comprender la estructura y el balance de clases del dataset Sign Language MNIST.
- Aplicar un flujo completo de aprendizaje supervisado: carga, preprocesamiento, partición, entrenamiento, validación y evaluación.
- Implementar un modelo base (MLP) como punto de referencia.
- Desarrollar una CNN que aproveche la estructura espacial de la imagen y aplicar técnicas de regularización.
- Evaluar con métricas de clasificación, matriz de confusión y curvas ROC.
- Probar los modelos con fotografías reales para medir su generalización.

## 3. KPIs

Los umbrales son los definidos por el equipo en la entrega del MLP. Los resultados corresponden a la CNN regularizada en el conjunto de prueba oficial (7.172 imágenes).

| KPI | Descripción | Umbral | Resultado CNN | Cumple |
|---|---|---|---|---|
| Accuracy | Proporción de imágenes bien clasificadas | ≥ 85 % | 90,39 % | Sí |
| Precision (macro) | Aciertos sobre predicciones de cada letra | ≥ 80 % | 0,90 | Sí |
| Recall (macro) | Proporción de cada letra que el modelo identifica | ≥ 80 % | 0,90 | Sí |
| F1-score (macro) | Equilibrio entre precisión y recall | ≥ 0,82 | 0,89 | Sí |
| Loss | Error de la función de pérdida | Menor que el MLP | 0,55 (MLP: 1,03) | Sí |
| Generalización | Diferencia entre accuracy de validación y prueba | Lo menor posible | 0,096 | Parcial |
| Fotos reales | Accuracy sobre fotografías externas | Sin umbral definido | 16,95 % (10 de 59) | No |

El KPI de generalización a fotografías reales no se cumple. Se reporta como la principal limitación del proyecto (sección 11).

## 4. Fuentes de datos

### 4.1 Sign Language MNIST

- **Formato:** archivos CSV `sign_mnist_train.csv` y `sign_mnist_test.csv`. Cada fila es una imagen aplanada de 28 × 28 píxeles en escala de grises (columnas `pixel1` a `pixel784`) más la columna `label`.
- **Volumen:** 27.455 muestras de entrenamiento, 7.172 de prueba y 34.627 en total.
- **Clases:** 24 letras estáticas del ASL. La J y la Z no están incluidas porque requieren movimiento. La etiqueta 9 no aparece en los datos, por lo que la red de salida usa 25 neuronas, aunque solo 24 clases tienen muestras.

### 4.2 Fotografías reales (`dataReal/`)

- 59 fotografías tomadas por el equipo, organizadas en 24 carpetas (una por letra, de A a Y sin J), con entre 2 y 5 imágenes por letra.
- Se usan **solo para evaluación**, nunca para entrenar.

### 4.3 Imágenes de referencia (`img/`)

Imágenes del alfabeto ASL usadas como material ilustrativo.

## 5. Variante propia del problema

Para diferenciar el trabajo de soluciones disponibles en internet, el equipo definió la siguiente variante:

- **Clases:** las 24 letras estáticas del ASL: A, B, C, D, E, F, G, H, I, K, L, M, N, O, P, Q, R, S, T, U, V, W, X, Y.
- **Semilla propia:** 42, usada en la partición de datos, en la inicialización de pesos y en el orden de los lotes.
- **Evaluación ante mayor dificultad:** prueba con fotografías reales tomadas en condiciones no controladas (iluminación, fondo, encuadre y resolución distintos a los del dataset).
- **Comparación:** MLP base frente a CNN regularizada, con la CNN base sin técnicas de regularización como experimento adicional (sección 10).

## 6. Preparación y análisis exploratorio (EDA)

### 6.1 Análisis exploratorio

- Verificación de dimensiones, tipos de datos, valores nulos y rango de píxeles (0 a 255).
- Análisis de la distribución de clases. En entrenamiento el dataset está razonablemente balanceado. En prueba la distribución es más desigual: la clase R tiene 144 imágenes y la clase E tiene 498. Por eso las métricas se reportan también por clase.
- Visualización de muestras para inspeccionar las señas.

### 6.2 Preprocesamiento

1. **Reestructuración:** matriz `(N, 784)` a tensores `(N, 28, 28, 1)` en `float32`.
2. **Normalización:** división por 255 para llevar los píxeles al rango [0, 1].
3. **Pipeline `tf.data`:** `shuffle` (solo en entrenamiento, semilla 42) → normalización → lotes de 64 → `prefetch`.
4. **Fotos reales:** se cargan en escala de grises, se redimensionan a 28 × 28 y se normalizan igual que el dataset.

### 6.3 Partición

| Subconjunto | Origen | Muestras |
|---|---|---|
| Entrenamiento | 80 % del CSV de entrenamiento, estratificado | 21.964 |
| Validación | 20 % del CSV de entrenamiento, estratificado | 5.491 |
| Prueba | CSV de prueba original | 7.172 |
| Fotos reales | `dataReal/` | 59 |

La partición usa `train_test_split(test_size=0.2, random_state=42, stratify=y)`.

## 7. Metodología CRISP-DM

| Fase | Trabajo realizado |
|---|---|
| 1. Comprensión del negocio | Problema de accesibilidad, objetivos y KPIs (secciones 1 a 3) |
| 2. Comprensión de los datos | Carga de CSV, dimensiones, rango de píxeles, distribución de clases y visualización de muestras |
| 3. Preparación de los datos | Partición estratificada con semilla 42, reestructuración, normalización, pipeline `tf.data` y carga de fotos reales |
| 4. Modelado | MLP base y CNN regularizada, con EarlyStopping y registro en TensorBoard |
| 5. Evaluación | Accuracy, loss, reporte por clase, matriz de confusión, curvas de aprendizaje, ROC, Grad-CAM y pruebas con fotos reales |
| 6. Despliegue | Modelos guardados en formato `.keras` en la carpeta `model/` y predicción sobre imágenes nuevas. Es un prototipo, no un despliegue en producción |

## 8. Modelos

### 8.1 MLP (modelo base de referencia)

| Capa | Configuración |
|---|---|
| Input | 28 × 28 × 1 |
| Flatten | 784 valores |
| Dense | 128 neuronas, ReLU |
| Dense (salida) | 25 neuronas, Softmax |

Sin técnicas de regularización. Sirve para medir cuánto aporta la convolución.

### 8.2 CNN regularizada (modelo final)

| Bloque | Capa | Configuración |
|---|---|---|
| Aumento de datos (solo en entrenamiento) | RandomRotation | factor 0,03 (≈ ±10,8°) |
| | RandomZoom | ±0,05 en alto y ancho |
| | RandomContrast | factor 0,1 |
| Extracción de características | Conv2D | 64 filtros de 3 × 3, ReLU |
| | BatchNormalization | — |
| | MaxPool2D | 2 × 2 |
| Clasificación | Flatten | — |
| | Dropout | 0,2 |
| | Dense | 128 neuronas, ReLU, inicialización he_normal |
| | Dense (salida) | 25 neuronas, Softmax |

**Justificación:** una seña es una forma espacial, y la convolución conserva la relación entre píxeles vecinos que el MLP pierde al aplanar la imagen. El aumento de datos simula variaciones naturales de posición e iluminación sin deformar la seña.

## 9. Optimización y regularización

| Técnica | Dónde | Propósito |
|---|---|---|
| Aumento de datos (rotación, zoom, contraste) | CNN | Reducir el sobreajuste a las condiciones exactas del dataset |
| Batch Normalization | CNN | Estabilizar las activaciones entre capas |
| Dropout (0,2) | CNN | Evitar que la red dependa de neuronas específicas |
| Inicialización he_normal | CNN (capa densa) | Facilitar el aprendizaje con activaciones ReLU |
| InverseTimeDecay | MLP y CNN | Reducir la tasa de aprendizaje a medida que avanza el entrenamiento |
| EarlyStopping | MLP y CNN | Detener cuando `val_loss` deja de mejorar (paciencia 5) y restaurar los mejores pesos |

**Configuración de entrenamiento (ambos modelos):** semilla 42, Adam con tasa inicial 0,001, InverseTimeDecay (`decay_steps=500`, `decay_rate=0,5`), `sparse_categorical_crossentropy`, batch size 64 y máximo de 30 épocas.

**Experimento de inicialización:** se comparó la CNN con `he_normal`, `glorot_uniform` y `RandomNormal` (desviación 0,1), con la misma semilla. Las curvas quedan en el notebook.

No se aplicó regularización L2 ni una búsqueda sistemática de hiperparámetros.

## 10. Evaluación de resultados

### 10.1 Comparación de modelos (conjunto de prueba oficial)

| Métrica | MLP (referencia) | CNN base (sin regularización) | CNN regularizada (final) |
|---|---|---|---|
| Accuracy | 69,39 % | 81,71 % | **90,39 %** |
| Loss | 1,03 | 1,00 | **0,55** |
| Precision (macro) | No calculada | 0,81 | 0,90 |
| Recall (macro) | No calculado | 0,81 | 0,90 |
| F1-score (macro) | No calculado | 0,80 | 0,89 |
| ROC-AUC (micro / macro) | No calculado | 0,990 / 0,989 | ≈ 0,96 |
| Accuracy en validación | 0,865 | 1,000 | 1,000 |
| Brecha validación − prueba | 0,171 | 0,183 | **0,096** |
| Épocas entrenadas | 29 | — | 13 |

> **Nota sobre la CNN base:** esa versión (sin augmentation, BatchNormalization ni Dropout, pero con EarlyStopping, InverseTimeDecay e he_normal en la capa densa) se entrenó en un notebook separado. Su código no está en el notebook de este repositorio. Los resultados se documentan en `informe_tecnico.md`.

**Lectura de la comparación:** la CNN regularizada supera a la base en accuracy (+8,7 puntos), en loss y en brecha de generalización. La base tiene un ROC-AUC levemente superior, por lo que la ventaja de la versión regularizada está en la precisión de la clasificación y en la generalización, no en la separación de clases medida por la curva ROC.

### 10.2 Desempeño por clase (CNN regularizada)

- **Mejor desempeño:** C y D (F1 1,00), B (0,99), A y P (0,98).
- **Peor desempeño:** R (F1 0,64; precisión 0,51), T (F1 0,68; recall 0,60), O (F1 0,81; recall 0,69), N (0,82) y K (0,84; recall 0,75).
- Las letras con peor desempeño tienen posiciones de dedos parecidas entre sí.

### 10.3 Evaluación con fotografías reales

| Indicador | Resultado |
|---|---|
| Total de imágenes | 59 |
| Predicciones correctas | 10 (A, C, L, O, Q e Y) |
| Predicciones incorrectas | 49 |
| Accuracy | 16,95 % |

Los errores suelen tener confianza muy alta. Por ejemplo, una foto de la letra A se predijo como I con 99,73 % de confianza. Casi la mitad de los errores (24 de 49) tiene una confianza igual o superior a 90 %.

### 10.4 Herramientas de evaluación del notebook

Reporte de clasificación por clase, matrices de confusión, curvas de aprendizaje, curva ROC con micro y macro AUC, Grad-CAM y predicciones sobre el conjunto de prueba y sobre las fotografías reales.

## 11. Conclusiones, limitaciones y recomendaciones

### 11.1 Conclusiones

1. La CNN regularizada es el mejor modelo del proyecto: 90,39 % de accuracy, frente a 69,39 % del MLP.
2. Dentro de la CNN, las técnicas de regularización mejoran la accuracy, el loss y la brecha de generalización respecto a la versión base.
3. El desempeño en el dataset no garantiza un buen desempeño en condiciones reales: con fotografías propias la accuracy cae a 16,95 %.

### 11.2 Limitaciones

- **Brecha con imágenes reales:** las fotografías se redimensionan directamente a 28 × 28, sin recorte ni centrado de la mano, a diferencia del encuadre controlado del dataset. Esto es una hipótesis que debe verificarse.
- **Validación posiblemente optimista:** la CNN alcanza accuracy 1,000 en validación y 0,904 en prueba. Esto sugiere imágenes casi duplicadas entre entrenamiento y validación, por lo que el conjunto de prueba es la medida más confiable.
- **Función `gap` del notebook:** calcula la pérdida de prueba menos el accuracy de validación, dos magnitudes distintas. No debe usarse como medida de generalización. La brecha válida es la diferencia entre accuracy de validación y de prueba.
- **Muestra pequeña de fotos reales:** 59 imágenes no permiten conclusiones estadísticas robustas por clase.
- **Métricas incompletas del MLP:** precision, recall, F1 y ROC-AUC no se calcularon.
- **Una sola semilla y una sola partición:** no se midió la variabilidad entre ejecuciones.
- **Sin estudio de ablación:** no se puede atribuir la mejora a una técnica específica.
- **Confianza no calibrada:** el modelo asigna confianzas altas a predicciones incorrectas.

### 11.3 Recomendaciones

1. Ampliar y diversificar las fotografías reales (personas, fondos, distancias e iluminación).
2. Alinear el preprocesamiento de las fotografías con el del dataset: recorte centrado en la mano y fondo uniforme.
3. Reconstruir la partición de validación para evitar imágenes casi idénticas entre entrenamiento y validación.
4. Calcular las mismas métricas para todos los modelos y repetir con varias semillas.
5. Incorporar un umbral de confianza para que el sistema indique "no reconocido" cuando la predicción no sea segura.
6. Para un producto real, considerar transfer learning con un modelo preentrenado y un detector de manos como etapa previa.

## 12. Estructura del proyecto

```text
Cnn_sign_Language_regularization/
├── data/                              # No versionada (.gitignore): colocar aquí los CSV de Kaggle
│   ├── sign_mnist_train.csv
│   └── sign_mnist_test.csv
├── dataReal/                          # 59 fotografías reales para prueba, una carpeta por letra (A–Y sin J)
├── img/                               # Imágenes de referencia del alfabeto ASL
├── model/                             # Modelos entrenados en formato .keras
│   ├── modelo_cnn.keras               # CNN regularizada (modelo final)
│   └── red_baseline_mlp.keras         # MLP de referencia
├── notebooks/
│   ├── cnn_regularization.ipynb       # Desarrollo completo
│   └── log/                           # Registros de TensorBoard
├── informe_tecnico.md                 # Informe técnico del proyecto
├── .gitignore
└── README.md
```

## 13. Cómo reproducir el proyecto

### 13.1 Requisitos

- Python 3.10 o superior.
- Librerías: `tensorflow` (Keras 3), `numpy`, `pandas`, `matplotlib`, `seaborn`, `scikit-learn`, `visualkeras`, `pillow`, `jupyter`.
- El notebook está configurado para ejecutarse en CPU, sin GPU.

### 13.2 Pasos

```bash
# 1. Clonar el repositorio y entrar a la carpeta
git clone <url-del-repositorio>
cd Cnn_sign_Language_regularization

# 2. Crear y activar un entorno virtual
python -m venv .venv
source .venv/bin/activate          # En Windows: .venv\Scripts\activate

# 3. Instalar dependencias
pip install tensorflow numpy pandas matplotlib seaborn scikit-learn visualkeras pillow jupyter

# 4. Crear la carpeta data/ y colocar allí sign_mnist_train.csv y sign_mnist_test.csv (Kaggle, Sign Language MNIST)

# 5. Abrir el notebook y ejecutar todas las celdas en orden
jupyter notebook notebooks/cnn_regularization.ipynb
```

Verifica que las rutas del notebook apunten a `data/`, `dataReal/` y `model/` antes de ejecutarlo. Al ejecutarlo se regeneran los modelos en `model/` y los registros en `notebooks/log/`.

> **Nota:** los resultados pueden variar levemente entre ejecuciones y equipos, aun con semilla fija, por diferencias de versión de TensorFlow y por la aleatoriedad del aumento de datos.
