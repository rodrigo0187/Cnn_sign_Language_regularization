# Informe técnico: Optimización y regularización de modelos de Deep Learning
 **Asignatura:** TLY1102 Ténicas avanzadas de machine learning I

 **Integrantes:** Rodrigo Aedo, Benjamin Figueroa y Martina López

 **Docente:** Jazna Meza

## 1. Descripción del problema

La comunicación mediante lengua de señas es fundamental para la inclusión de personas con discapacidad auditiva. Sin embargo, la interpretación de señas requiere conocimientos especifícos y puede representar una dificultad para quienes no conocen este lenguaje.

A partir de este problema, se propone desarrollar un modelo de inteligencia artificial capaz de reconocer imágenes de manos que representan letras del alafabeto de la lengua de señas Americana ($ASL$), utilizando técnicas de Deep Learning.

El sistema recibe una imagen de una seña, procesa sus características visuales y entrega una predicción que corresponda a la letra que representa.

Como vista de negocio, esta solución podría servir como base para futuras herramientas de apoyo a la comunicación que faciliten el reconocimiento de señas.

### 1.1 Alcance de proyecto

Se trabajará con las 24 clases del alfabeto ASL, excluyendo las letras $J$ y $Z$ ya que requieren movimiento para su representación.

Se implementarán dos arquitecturas:

* **MLP:** Como modelo base para comparar.
* **CNN:** Como modelo mejorado, incorporando técnicas de regularización y transformación de imágenes.

## 2. Objetivos

### 2.1 Objetivo general

Desarrollar, optimizar y evaluar modelos de Deep Learning para la clasificación de imágenes del conjunto de datos Sign Language MNIST, con las arquitecturas MLP y CNN, aplicando técnicas de regularización y comparando sus resultados para seleccionar el mejor modelo.

### 2.2 Objetivos específicos

* Implementar un modelo base MLP para tener un rendimiento de referencia.
* Desarrollar una arquitectura CNN que permita extraer características espaciales de las imágenes.
* Aplicar técnicas de regularización y optimización para mejorar la generalización.
* Evaluar los modelos a partir de métricas de clasificación. 
* Comparar los resultados obtenidos de ambas arquitecturas.
* Probar el modelo sobre imágenes de prueba y fotografías reales para analizar las capacidades y limitaciones del sistema.

## 3. KPIs

Para evaluar el cumplimiento de los objetivos se establecieron indicadores de desempeño para medir la capacidad de clasificación y generalización de los modelos.

* Accuracy
* Precision
* Recall
* F1-score
* Loss
* Generalización

## 4. Fuente de datos

Se utiliza Sign Language MNIST, el cual se encuentra almacenado en archivos CSV, donde cada registro contiene una etiqueta correspondiente a la clase y 784 valores numéricos que representan los píxeles de una imagen.

### 4.1 Características principales
| Característica | Descripción |
| ---- | ---- |
| Dataset | Sign Language MNIST |
| Tipo de datos | Imágenes |
| Tamaño | 28 x 28 píxeles |
| Canales | 1 en escala de grises |
| Píxeles por imagen | 784 |
| Archivos | sign_mnist_train.csv y sign_mnist_test.csv |
| Decisión | Se excluye la J y Z por requerir movimiento | 
| Semilla | 42 |

### 4.2 Variante del problema

Se seleccionó como variante propia todas las clases estáticas disponibles del alfabeto, eso quiere decir que se consideraron las siguientes 24 clases: **A, B, C, D, E, F, G, H, I, K, L, M, N, O, P, Q, R, S, T, U, V, W, X, Y**. Al elegir la totalidad de letras se puede abordar un problema de clasificación multiclase más amplio.



### 4.3 Conjunto de imágenes reales

Se incorporó un directorio llamado 'dataReal', el cual contiene fotografías utilizadas para realizar experimentos. Esto permite observar el comportamiento del modelo frente a imágenes distintas de las utilizadas en el dataset.

## 5. EDA y preprocesamiento

Los archivos CSV se cargan utilizando Pandas. Estan separados en entrenamiento con $27.455$ datos y prueba con $7.172$, cada uno con 784 píxeles por imagen. Luego se separan las características correspondientes a los píxeles y las etiquetas para trabajar independientemente con las imágenes y sus respectivas clases.

Se realizó un análisis de distribución de clases para identificar que no representan exactamente la misma cantidad de muestras, por lo que se consideró mantener una partición estratificada durante la preparación de los datos.

### 5.1 Preprocesamiento de los datos

El conjunto de entrenamiento se dividió en dos subconjuntos, entrenamiento con un 80% y validación con un 20%.

Se normalizaron los valores de los píxeles de un rango de 0 a 255 a un rango entre 0 y 1

## 6. Metodología CRISP-DM

Se considera la metodología CRISP-DM, que permite estructurar el proceso en seis fases:

* **Comprensión del negocio:** Se identificó la necesidad de un modelo capaz de reconocer letras del alfabeto de lengua de señas a partir de imágenes.

* **Comprensión de los datos:** Se seleccionó Sign Language MNIST y se analizaron sus características principales, tambien se incorporó un conjunto de fotografías reales para pruebas adicionales.

* **Preparación de los datos:** Se carga el dataset, se realiza una separación de características y etiquetas, división de datos y normalización de píxeles.

* **Modelado:** Se desarrollaron dos arquitecturas de redes neuronales: MLP como referencia inicial y CNN la cual incorpora capas convolucionales y técnicas de regularización.

* **Evaluación:** Se analizaron los resultados mediante Accuracy, Loss, Precision, Recall y F1-score. También matrices de confusión, curvas de aprendizaje y visualizaciones de Grad-CAM para comprender el comportamiento de los modelos.

* **Despliegue:** Se guardan los modelos en formato '.keras', permitiendo conservar sus arquitecturas y pesos para utilizarlos sin necesidad de repetir el entrenamiento. Se menciona que el desarrollo corresponde a un prototipo funcional de clasificación y no contempla un despliegue en producción.

## 7. Desarrollo de modelos

### 7.1 MLP
| Capa | Configuración | 
| ---- | ---- | 
| Entrada | 28x28x1 |
| Flatten | Aplanar a un vector unidimensional |
| Dense | 128 neuronas, ReLU |
| Dense | 25 salidas, Softmax | 

### 7.2 CNN
| Capa | Configuración |
| ---- | ---- |
| Entrada | 28x28x1 |
| RandomRotation | Factor 0.03 |
| RandomZoom | Entre -0.05 y 0.05 |
| RandomContrast | Factor 0.1 |
| Conv2D | 64 filtros, kernel 3x3, ReLU |
| BatchNormalization | Normalización por lotes |
| MaxPooling2D | 2x2 |
| Flatten | Aplanar a un vector unidimensional | 
| Dropout | 0.2 |
| Dense | 128 neuronas, ReLU |
| Dense | 25 salidas, Softmax |

## 8. Optimización y regularización

Las técnicas utilizadas para mejorar el entrenamiento y reducir el overfitting fueron las siguientes:

* **Data Augmentation:** Se agregaron transformaciones sobre ls imágenes durante el entrenamiento para generar pequeñas variaciones, simular cambios de acercamiento y variaciones de contraste, con el fin de que el modelo observe estas diferentes variaciones de las imágenes originales para favorecer el aprendizaje de caracteísticas más robustas.

* **Batch Normalization:** Se incorporó una capa de Batch Normalization despues de la capa convolucional para normalizar las activaciones durante el entrenamiento para asi mantener una distribución más estable de los valores que recibe la siguiente capa, mejorando la estabilidad.

* **Dropout:** Se utiliza un dropout con una tasa de 0.2 para desactivar aleatoriamente un 20% de las neuronas durante el entrenamiento, evitando que la red dependa de definidas conexiones, para asi reducir el sobreajuste y mejorar la generalización.

* **Early Stopping:** Se utiliza con 'val_loss' como criterio de seguimiento, con una configuración de paciencia de 5 épocas y la restauración de los mejores pesos, esto es para detener el entrenamiento cuando no se observen mejoras en la validación, evitando continuar el entramiento innecesariamente.

* **Invers time decay:** Se utiliza una tasa de aprendizaje inicial de 0.001, junto con el optimizador Adam, para reducir progresivamente la tasa de aprendizaje a medida que avanza el entrenamiento, facilitando el ajuste de los pesos, consiguiendo un aprendizaje más estable.

* **He Normal:** Se realizo un experimento adicional para comparar diferentes métodos de inicialización de pesos en la CNN, considerando 'he_normal' y 'RandomNormal' con desviación estándar 0.1 y semilla 42, con el propósito de observar como la inicialización de pesos influye en el comportamiento y en la evolución de las curvas de aprendizaje.

## 9. Evaluación

| Métrica | MLP | CNN |
| ---- | ---- | ---- |
| Accuracy | 69,39% | 90,39% |
| Loss | 1,03 | 0,55 |
| Épocas de entrenamiento | 29 | 13 |
| Tiempo de entrenamiento | 1,18 minutos | 10,07 minutos |

Los resultados muestran que el mejor modelo es CNN que alcanza una exactitud de 90,39% superando al MLP en aprox. 21 puntos porcentuales. A esto se le suma que la pérdida disminuye en la CNN. Esto indica que la arquitectura convolucional realiza predicciones más acertadas sobre las imágenes de prueba.

Se realizó un análisis de clasificación por clase, dando por resultados que las letras $C$ y $D$ presentan un F1-score elevado con 1.00, mientras que la $R$ presenta dificultades con un F1-score de 0.64.

### 9.1 Prueba imágenes reales

Como se nombro anteriormente, se realizó una prueba complementaria con imágenes reales realizando señas del alfabeto, sus resultados fueron los siguientes:

| Indicador | Resultado |
| ---- | ---- |
| Total imágenes | 59 | 
| Predicciones correctas | 10 |
| Predicciones incorrectas | 49 |
| Accuracy | 16,95% |

Esto indica que el modelo presenta dificultades para reconocer fotografías externas, debido a la iluminación, fondo, orientación y posición de la mano. Con esta prueba se identifico una limitación en la generalización frente a imágenes con un entorno diferente.

## 10. Comparación

| Criterio | MLP | CNN |
| ---- | ---- | ---- |
| Estructura | Capas densas | Filtros convolucionales |
| Características visuales | Aprende relaciones entre valores de entrada | Extrae patrones espaciales | 
| Accuracy | 69,39% | 90,39% |
| Épocas | 29 | 13 |
| Tiempo | 1,18 min | 10,07 min | 
| Regularización | No incorpora | Data Augmentation, Batch Normalization, Dropout |

Como se puede observar en la tabla comparativa, la CNN logra un mejor desempeño respecto al MLP, esto se puede relacionar con su capacidad de conservar la estructura espacial de las imágenes, que permite que se identifiquen características visuales importantes para diferenciar las señas.

Sin embargo, se puede notar que consume mas recursos computacionales al ser más compleja, con un mayor costo de entrenamiento.

En función de los resultados, se escoge la red neuronal convolucional como el modelo con mejor desempeño para la clasificación de imágenes del dataset Sign Languge MNIST.

## 11. Conclusión

En el desarrollo del proyecto se implementó y comparó dos arquitecturas de Deep learning para la clasificación de imágenes de señas.

Se demostró que MLP tiene un bajo desempeño respecto de CNN para el reconocimiento de las 24 clases estáticas, añadiendo que la incorporación de técnicas como Data Augmentation, Batch Normalization, Dropoout y Early Stopping, permitierón desarrollar una arquitectura más compleja para mejorar el aprendizaje y la generalización.

En conclusión, la CNN fue la arquitectura más efectiva dentro de los experimentos realizados, aunque todavía requiere mejoras para conseguir un reconocimiento más confiable en situaciones reales.

### 11.1 Limitaciones

Se identificaron las siguientes limitaciones en el desarrollo:

* Imágenes pequeñas de 28x28 píxeles.
* Solo reconoce señas estáticas, por lo cual se descartaron la $J$ y $Z$.
* Diferencias visuales entre las imágenes del dataset y las fotografías externas.
* Clases con mayor dificultad de clasificación.
* Cnn requiere más tiempo de entrenamiento que MLP.
* Las pruebas demuestran que aun no se puede ocupar el modelo en un entorno real.

### 11.2 Recomendaciones

Las posibles mejoras a futuro:

* Agregar más fotografías reales al entrenamiento.
* Experimentar con diferentes configuraciones de hiperparámetros.
* Analizar las clases que presentan mayores errores en la matriz de confusión.
* Realizar nuevas pruebas con imágenes reales bajo condiciones diferentes de iluminación y fondo.
