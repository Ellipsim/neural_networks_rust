# Experimentos

Este documento recoge la experimentación realizada con las redes de
[`neural_networks_rust`](../README.md) sobre MNIST. Las cifras proceden de
[`results/experiments.csv`](results/experiments.csv), que contiene 19 ejecuciones con
el formato de registro actual (26 columnas, incluidas las métricas de validación, el
error de entrenamiento final y la revisión de git). Las ejecuciones realizadas con
formatos de registro anteriores se resumen en la sección 3.

## 1. Metodología

- **Datos:** las 60 000 imágenes de entrenamiento se dividen, con semilla fija, en
  50 000 para entrenar y 10 000 para validación. Las 10 000 imágenes del conjunto de
  prueba solo se usan para informar del resultado, no para elegir hiperparámetros.
- **Preprocesado:** píxeles normalizados a `[0, 1]`.
- **Pérdida:** entropía cruzada con capa de salida softmax.
- **Parada temprana:** paciencia 5 (10 en los modelos entrenados con SGD) y mejora
  mínima 0,001 sobre la pérdida de validación, con restauración de los pesos de la mejor
  época. «Mejor época» y «ejecutadas» se refieren a estas dos cantidades.
- **Métricas de validación:** se registran en la mejor época (la de menor pérdida de
  validación), que es la que se restaura al final.
- **Error de entrenamiento:** se mide al final, con los pesos restaurados, sobre las
  50 000 imágenes de entrenamiento. No es la media móvil que se imprime durante cada
  época.
- **Métrica principal:** tasa de error sobre el conjunto de prueba
  (`1 − aciertos / 10 000`), que es la que usa el enunciado.
- **Semillas:** salvo que se indique otra, la semilla es 42. La semilla controla a la vez
  la inicialización de pesos, el orden de los lotes y la partición de validación, por lo
  que la dispersión entre semillas incluye las tres fuentes de variación.
- **Ruido de medida:** una imagen del conjunto de validación o de prueba equivale a
  0,01 puntos porcentuales. En el MLP, la desviación típica entre semillas es de
  0,10–0,16 puntos de error de test y de 0,17–0,28 puntos de precisión de validación
  (E2, tres semillas). Se considera que las diferencias menores que eso no son
  distinguibles del azar.

## 2. Resultados

### 2.1 E1. Modelos de referencia del enunciado

| Modelo | Configuración | Error test (enunciado) | Error test (propio) | Error entrenamiento (enunciado) | Error entrenamiento (propio) | Precisión validación | Mejor época / ejecutadas | Tiempo |
|---|---|---|---|---|---|---|---|---|
| Una capa softmax (784-10) | SGD, lr 0,1, lote 32 | 7,8 % | 7,54 % | 5,6 % | 7,02 % | 92,00 % | 13 / 23 | 2,4 s |
| MLP 784-256-10, sigmoide y softmax | SGD, lr 0,1, lote 32 | 3,0 % | 1,97 % | 0,0 % | 0,13 % | 97,93 % | 70 / 80 | 62,8 s |
| CNN (1-16-32-800-128-10) | SGD, lr 0,05, lote 32 | 2,7 % | 1,20 % | — | 0,42 % | 98,71 % | 6 / 16 | 123,5 s |

Todas con semilla 42. La CNN entrenada con Adam (lr 0,001, lote 32) dio un 1,09 % de
error de test en ejecuciones anteriores (sección 3); está pendiente repetirla con el
formato actual para tener también su error de entrenamiento.

**Lectura.**

- **Softmax:** el error de test (7,54 %) es coherente con el del enunciado (7,8 %), lo que
  apoya que la implementación base es correcta. El error de entrenamiento propio (7,02 %)
  es mayor que el de referencia (5,6 %); una explicación posible, no comprobada, es que la
  parada temprana (época 23) cortó el entrenamiento antes que el procedimiento de
  referencia.
- **MLP de 256 sigmoides:** mejora la referencia del enunciado (1,97 % frente a 3,0 %) y
  casi no comete errores en entrenamiento (0,13 %). La diferencia entre el error de
  entrenamiento y el de test (1,84 puntos) indica sobreajuste.
- **CNN:** 1,20 % con SGD frente al 2,7 % de referencia. Entrenada con Adam da 1,09 %; la
  diferencia (11 imágenes, una sola semilla) no es concluyente. SGD tardó 123 s frente a
  unos 82 s con Adam.
- **Comparación entre el MLP de 256 sigmoides (1,97 %) y el MLP de 128-64 con ReLU y Adam
  (≈ 2,4 %, E2):** difieren a la vez en tamaño, profundidad, activación y optimizador, por
  lo que no se puede atribuir la diferencia a ninguno de ellos. Los experimentos E4 y E5
  están pensados para aislar esos factores.

### 2.2 E2. Tasa de aprendizaje

MLP 784-128-64-10 con ReLU, lote 32.

**Adam, tres semillas (1, 2 y 3).** Media ± desviación típica muestral.

| Tasa de aprendizaje | Precisión validación | Error test | Error entrenamiento | Mejor época (semillas 1, 2, 3) | Tiempo medio |
|---|---|---|---|---|---|
| 0,0001 | 97,42 ± 0,28 % | 2,46 ± 0,10 % | 0,52 ± 0,25 % | 24, 24, 19 | 16,9 s |
| 0,0003 | 97,44 ± 0,17 % | 2,33 ± 0,10 % | 0,43 ± 0,25 % | 13, 8, 12 | 10,5 s |
| 0,001 | 97,33 ± 0,20 % | 2,51 ± 0,16 % | 0,98 ± 0,38 % | 7, 4, 5 | 6,8 s |
| 0,003 | **[PENDIENTE]** | | | | |

**SGD, semilla 42.**

| Tasa de aprendizaje | Precisión validación | Error test | Error entrenamiento | Mejor época / ejecutadas | Tiempo |
|---|---|---|---|---|---|
| 0,01 | 97,40 % | 2,33 % | 0,30 % | 42 / 52 | 21,0 s |
| 0,1 | 97,51 % | 2,40 % | 0,51 % | 8 / 18 | 7,6 s |
| 0,5 | 96,83 % | 3,08 % | 1,75 % | 5 / 15 | 6,4 s |

**Lectura.**

- **Adam:** las diferencias entre las tres tasas (hasta 0,17 puntos de error de test y
  0,11 de validación) son del mismo orden que la dispersión entre semillas, por lo que con
  tres semillas no se puede declarar una tasa ganadora. Sí aparecen dos tendencias
  consistentes en las tres semillas: cuanto menor es la tasa, más tarde llega la mejor
  época y más tarda el entrenamiento (≈ 17 s frente a ≈ 7 s); y con 0,001 el error de
  entrenamiento final es mayor (0,98 % frente a ≈ 0,5 %), porque la parada por validación
  corta antes.
- **Elección:** por el criterio de validación, 0,0003 tiene la mayor media (97,44 %) y la
  menor dispersión, con un tiempo intermedio. Es una elección práctica, no una
  diferencia estadísticamente establecida.
- **SGD:** 0,01 y 0,1 son equivalentes dentro del ruido; 0,5 es claramente peor (unos
  0,6 puntos menos de validación y mayor error de entrenamiento, 1,75 %), compatible con
  un paso demasiado grande.
- **Adam frente a SGD** en este MLP: los resultados (2,3–2,5 % de error de test) son
  indistinguibles con los datos disponibles.
- Una ejecución anterior con Adam y lr 0,003 (semilla 42, formato de registro previo) dio
  96,92 % de validación y 2,90 % de error de test, peor que las demás; al ser una sola
  semilla, se repetirá con tres para completar la tabla.

### 2.3 E3. Tamaño de lote

MLP 784-128-64-10 con ReLU, Adam, lr 0,001, semilla 42.

| Tamaño de lote | Precisión validación | Error test | Error entrenamiento | Mejor época / ejecutadas | Tiempo |
|---|---|---|---|---|---|
| 16 | 97,63 % | 2,27 % | 0,47 % | 8 / 13 | 12,9 s |
| 32 | 97,53 % | 2,41 % | 1,08 % | 4 / 9 | 6,2 s |
| 64 | 97,71 % | 2,04 % | 0,44 % | 8 / 13 | 6,4 s |
| 128 | 97,72 % | 2,20 % | 0,47 % | 8 / 13 | 6,0 s |

**Lectura.**

- Las precisiones de validación de las cuatro configuraciones se mueven en un rango de
  0,19 puntos (19 imágenes) con una sola semilla, dentro de la dispersión observada en
  E2. No hay evidencia de que el tamaño de lote importe entre 32 y 128.
- Un lote de 16 duplica el tiempo de entrenamiento (12,9 s frente a ≈ 6 s) sin una mejora
  distinguible del ruido.
- La ejecución con lote 32 tiene un error de entrenamiento mayor (1,08 %) y la mejor época
  muy temprana (4). Es el mismo patrón que se observa con lr 0,001 en E2: con esta
  combinación, la parada por pérdida de validación tiende a cortar pronto.
s
### 2.4 Resumen de lo que se puede afirmar

1. **El tipo de modelo es el factor dominante:** CNN (1,09–1,20 % de error de test), MLP
   (≈ 2,0–2,6 %) y softmax simple (7,5 %).
2. **Dentro del MLP, los hiperparámetros probados no producen diferencias distinguibles
   del ruido entre semillas** (≈ 0,1–0,16 puntos): Adam con lr entre 0,0001 y 0,001, SGD
   con lr entre 0,01 y 0,1, y lotes de 32 a 128. Solo SGD con lr 0,5 es claramente peor.
3. **Las tres referencias del enunciado se reproducen o se mejoran** en error de test
   (7,54 %, 1,97 % y 1,20 % frente a 7,8 %, 3,0 % y 2,7 %).
4. **Limitaciones:** E1, SGD y E3 usan una sola semilla; E2 con Adam usa tres. Con tan
   pocas semillas solo se pueden detectar diferencias grandes.
