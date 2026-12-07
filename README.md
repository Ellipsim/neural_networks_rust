# Redes neuronales desde cero en Rust: reconocimiento de dígitos MNIST

Implementación propia, en Rust, de redes neuronales densas y convolucionales para clasificar
los dígitos manuscritos de [MNIST](http://yann.lecun.com/exdb/mnist/).
Las únicas bibliotecas de terceros que se usan son para álgebra lineal con arrays
(`ndarray`) y generación de números aleatorios (`rand`) (véase
[Dependencias y atribuciones](#dependencias-y-atribuciones)).

## Resultados

Error sobre el conjunto de prueba (10 000 imágenes), con semilla 42.
Las cifras proceden de [`docs/results/experiments.csv`](docs/results/experiments.csv).

| Modelo | Arquitectura | Optimizador | Aciertos | Error test | Tiempo de entrenamiento |
|---|---|---|---|---|---|
| MLP | 784-128-64-10 (ReLU, ReLU, softmax) | Adam, lr 0,001, lote 32 | 9759 / 10 000 | 2,41 % | ≈ 5 s |
| CNN | Conv(16)–Pool–Conv(32)–Pool–Dense(128)–Dense(10) | Adam, lr 0,001, lote 32 | 9891 / 10 000 | **1,09 %** | ≈ 80 s |

Los tiempos corresponden a una ejecución en modo `--release` con una gráfica RX 9070XT (16 GB VRAM) y 32 GB de ram  en Windows 11. Los detalles sobre cada experimentos (variación de hiperparámetros, comparación con los modelos de referencia del
enunciado, varias semillas) se puede encontrar en [`docs/experiments.md`](docs/experiments.md).

## Requisitos

- Rust estable con soporte para la edición 2024 (`rustup update`).
- Los cuatro ficheros de MNIST (véase la siguiente sección).

## Datos

Los datos de MNIST vienen incluidos en el repositorio de Github de este proyecto. En su ausencia se encuentran disponnibles en <http://yann.lecun.com/exdb/mnist/> y se deben colocar en una carpeta por fichero, como espera `src/main.rs`):

```
data/
├── train-images-idx3-ubyte/train-images.idx3-ubyte
├── train-labels-idx1-ubyte/train-labels.idx1-ubyte
├── t10k-images-idx3-ubyte/t10k-images.idx3-ubyte
└── t10k-labels-idx1-ubyte/t10k-labels.idx1-ubyte
```

Se realiza un análisis del formato IDX  en [`docs/data.md`](docs/data.md).

## Uso

```bash
# Compilar y entrenar (se recomienda usar --release, en caso contrario el entrenamiento será muy lento)
cargo run --release



# Ver todas las opcionescargo run --release -- --help
# Ejecutar los tests
cargo test  --- --
```

### Opciones de entrenamiento

Todos los parámetros del experimento se pasan por línea de comandos tras `--`
(si no se indican, se usa el valor por defecto):

| Opción | Valores | Por defecto | Descripción |
|---|---|---|---|
| `--model` | `cnn`, `mlp`, `softmax` | `cnn` | Red a entrenar. `softmax` es una única capa softmax (784-10). |
| `--hidden` | lista separada por comas | `128,64` | Neuronas de cada capa oculta. Solo con `--model mlp`. |
| `--activation` | `relu`, `sigmoid` | `relu` | Activación de las capas ocultas. Solo con `--model mlp`. |
| `--optimizer` | `adam`, `sgd` | `adam` | Optimizador. |
| `--lr` | número real | `0.001` | Tasa de aprendizaje. |
| `--batch-size` | entero | `32` | Tamaño del mini-lote. |
| `--epochs` | entero | `30` | Número máximo de épocas. |
| `--seed` | entero | `42` | Semilla de inicialización, partición de validación y barajado. |
| `--patience` | entero | `5` | Épocas sin mejora antes de parar. |
| `--min-delta` | número real | `0.001` | Mejora mínima de la pérdida de validación. |
| `--validation-size` | entero | `10000` | Imágenes reservadas para validación. |
| `--notes` | texto | vacío | Texto libre que se guarda en el CSV de resultados. |

La arquitectura de la CNN es fija (véase más abajo); de ella solo se pueden
cambiar el optimizador y los hiperparámetros de entrenamiento.

Ejemplos:

```bash
# Red softmax de una capa, con SGD
cargo run --release -- --model softmax --optimizer sgd --lr 0.1 --epochs 100 --patience 10

# Perceptrón de una capa oculta de 256 sigmoides
cargo run --release -- --model mlp --hidden 256 --activation sigmoid --optimizer sgd --lr 0.1 --epochs 100 --patience 10

# Perceptrón 784-128-64-10 con Adam, otra semilla y una nota
cargo run --release -- --model mlp --lr 0.0003 --seed 2 --notes "E2 adam lr=0.0003 seed=2"

# CNN con Adam (configuración por defecto, el mejor resultado obtenido)
cargo run --release -- --model cnn --optimizer adam --lr 0.001 --batch-size 32
```

### Qué hace cada ejecución

1. interpreta y valida las opciones (si alguna es incorrecta, muestra el error y la ayuda);
2. carga MNIST y separa `--validation-size` imágenes del conjunto de entrenamiento para validación;
3. entrena la red e imprime una línea por época, en cuanto termina, con la pérdida y la
   precisión de entrenamiento y de validación; la parada temprana restaura los pesos de la mejor época;
4. calcula el error de entrenamiento con los pesos finales y evalúa **una sola vez** sobre el
   conjunto de prueba;
5. guarda las métricas por época en `docs/results/runs/run_<timestamp>.csv` y añade
   una línea de resumen a `docs/results/experiments.csv` (la crea con su cabecera si no existe).

## Estructura del proyecto

```
.
├── Cargo.toml
├── data/                       # ficheros MNIST (no versionados)
├── docs/
│   ├── data.md                 # formato IDX de MNIST
│   ├── experiments.md          # memoria de experimentos
│   └── results/                # CSV con los resultados de cada ejecución
├── src/
│   ├── main.rs                 # ejecutable de entrenamiento y evaluación
│   ├── lib.rs
│   ├── data/
│   │   ├── mnist.rs            # lectura IDX, división entrenamiento/validación
│   │   └── preprocessing.rs    # normalización y codificación one-hot
│   ├── functions/
│   │   ├── activation.rs       # sigmoide, ReLU, softmax y derivadas
│   │   └── loss.rs             # error cuadrático medio y entropía cruzada
│   ├── neural_network/
│   │   ├── network.rs          # red, propagación y retropropagación
│   │   ├── layer.rs            # trait Layer (forward / backward)
│   │   ├── layer/
│   │   │   ├── dense.rs        # capa totalmente conectada
│   │   │   ├── conv2d.rs       # convolución (im2col + multiplicación de matrices)
│   │   │   ├── max_pool2d.rs   # max-pooling
│   │   │   └── flatten.rs      # (N, C, H, W) → (N, C·H·W)
│   │   ├── optimizers.rs       # trait Optimizer
│   │   ├── optimizers/
│   │   │   ├── sgd.rs          # descenso de gradiente estocástico
│   │   │   └── adam.rs         # Adam
│   │   ├── training.rs         # bucle de entrenamiento y parada temprana
│   │   ├── evaluation.rs       # pérdida, precisión y matriz de confusión
│   │   ├── gradients.rs
│   │   ├── parameters.rs
│   │   └── tensor.rs
│   └── utils/
│       ├── experiment.rs       # registro de experimentos en CSV
│       ├── metrics.rs          # precisión, exhaustividad y F1 por clase
│       └── visualization.rs    # salida por consola
└── tests/
    ├── mnist_tests.rs          # carga de ficheros IDX (casos válidos e inválidos)
    └── network_tests.rs        # comprobación numérica del gradiente
```

## Implementación

### Capas

Todas las capas implementan el trait `Layer`, con `forward` (devuelve la salida y
una caché con lo necesario para la retropropagación) y `backward` (recibe el
gradiente de la salida y devuelve el gradiente de la entrada y de los
parámetros). Las funciones de activación se aplican en `Network`, entre capas.

- **`DenseLayer`**: `y = x * W + b`. Los gradientes de los parámetros se promedian sobre el lote.
- **`Conv2D`**: convolución sin relleno (`valid`) con paso configurable. Se implementa
  con *im2col*: se reorganiza la entrada en una matriz de columnas y todo el lote se
  procesa con una única multiplicación de matrices; en la retropropagación se
  reparte el gradiente de vuelta con sumas sobre ventanas.
- **`MaxPool2D`**: guarda la posición del máximo de cada ventana y le asigna todo el
  gradiente en la retropropagación.
- **`Flatten`**: aplana `(lote, canales, alto, ancho)` a `(lote, características)`.

### Función de pérdida y retropropagación

La capa de salida usa **softmax** con **entropía cruzada**. Al combinarlas, el
gradiente respecto a las sumas ponderadas de la última capa es simplemente
`predicción − objetivo`, que es el punto de partida de `Network::backward`. Para
las capas intermedias se multiplica el gradiente por la derivada de la activación
correspondiente (ReLU, sigmoide o lineal).

### Inicialización

Pesos uniformes en `[-l, l]` y sesgos a cero:

- ReLU (He): `l = sqrt(6 / fan_in)`.
- Sigmoide y capa softmax (Xavier/Glorot): `l = sqrt(6 / (fan_in + fan_out))`.

### Optimizadores

- **SGD** con tasa de aprendizaje fija.
- **Adam** (Kingma y Ba, 2015): `β1 = 0,9`, `β2 = 0,999`, `ε = 1e-8`, con corrección del sesgo.

### Entrenamiento

- Las imágenes se normalizan a `[0, 1]` (`píxel / 255`).
- Se separan 10 000 imágenes de validación (mezcla con semilla fija); se entrena con las 50 000 restantes.
- Mini-lotes con barajado en cada época.
- **Parada temprana** sobre la pérdida de validación (paciencia 5, mejora mínima 0,001)
  y restauración de los pesos de la mejor época.
- El conjunto de prueba solo se usa al final, para informar del resultado.

### Red convolutiva (`Network::mnist_cnn`)

| Capa | Salida | Activación |
|---|---|---|
| Entrada | 1 × 28 × 28 | |
| Conv2D 3×3, 16 filtros | 16 × 26 × 26 | ReLU |
| MaxPool 2×2 | 16 × 13 × 13 | |
| Conv2D 3×3, 32 filtros | 32 × 11 × 11 | ReLU |
| MaxPool 2×2 | 32 × 5 × 5 | |
| Flatten | 800 | |
| Dense | 128 | ReLU |
| Dense | 10 | softmax |

## Tests

```bash
cargo test
```

- `tests/mnist_tests.rs` y los tests unitarios de `src/data/` comprueban la lectura
  de ficheros IDX, incluidos números mágicos inválidos, cabeceras incompletas,
  etiquetas fuera de rango y desajuste entre imágenes y etiquetas.
- `src/functions/`, `src/utils/metrics.rs` y `src/data/preprocessing.rs` incluyen tests
  unitarios de activaciones, pérdidas, métricas y preprocesado.
- `tests/network_tests.rs` verifica el cálculo del gradiente comparándolo con
  diferencias centradas, `(J(θ+ε) − J(θ−ε)) / 2ε`, para un perceptrón multicapa y
  para una red convolutiva pequeña (convolución, *pooling*, aplanado y capa densa). Con `f32` se usa `ε = 1e-3` y una tolerancia de `1e-3` absoluta más un 3 % relativo. Ambos tests pasan (43 y 47 parámetros comprobados). En total, `cargo test` ejecuta 46 tests (38 unitarios, 6 de integración y 2 de gradiente).

## Reproducibilidad

- Semilla fija (`42`) para la inicialización de pesos, la división de validación y el
  barajado de lotes. Ejecuciones repetidas con el mismo código y la misma semilla
  dan exactamente los mismos resultados (véanse las ejecuciones idénticas en
  `docs/results/experiments.csv`).
- Las versiones exactas de las dependencias están fijadas en `Cargo.lock`.
- Cada línea de `experiments.csv` guardzaje, el tamaño de lote, las épocas y la semilla.

## Uso de inteligencia artificial

**Herramientas:** Claude y ChatGPT en sus modalidades gratuitas.

### Qué se ha hecho con ayuda de IA

Consta en las conversaciones mantenidas con el asistente:

- **Revisión de la organización del repositorio** y del código ya escrito: detección de
  código duplicado (activaciones y pérdidas implementadas dos veces, dos versiones de
  `ConfusionMatrix`), de módulos sin usar (`momentum.rs`) y de fallos menores
  (formato de porcentajes, dependencias repetidas en `Cargo.toml`, errores en
  `docs/data.md`).
- **Borrador de este `README.md`**, redactado a partir del código y de
  `docs/results/experiments.csv`, y revisado por el autor.
- **Propuesta de test de comprobación numérica del gradiente**
  (`tests/network_tests.rs`). [COMPLETAR: indicar si el código se ha adaptado, si
  compila y si pasa; el asistente no pudo ejecutarlo.]
- **Análisis de los resultados** de `experiments.csv` y propuesta de un plan de
  experimentos (barrido de tasa de aprendizaje, tamaño de lote, neuronas ocultas,
  activaciones y semillas). Las cifras que se citan proceden de ejecuciones reales
  del programa, no de la IA.

### Autoría de cada módulo

| Módulo | Autoría y papel de la IA |
|---|---|
| `src/data/` (lectura IDX, división, preprocesado) | [COMPLETAR] |
| `src/functions/` (activaciones, pérdidas) | [COMPLETAR] |
| `layer/dense.rs`, `layer/flatten.rs` | [COMPLETAR] |
| `layer/conv2d.rs` (im2col y su retropropagación) | [COMPLETAR] |
| `layer/max_pool2d.rs` | [COMPLETAR] |
| `network.rs` (propagación, retropropagación, inicialización) | [COMPLETAR] |
| `optimizers/` (SGD, Adam) | [COMPLETAR] |
| `training.rs`, `evaluation.rs` | [COMPLETAR] |
| `utils/` (registro de experimentos, métricas) | [COMPLETAR] |
| `tests/` | [COMPLETAR] |
| Memoria y documentación | [COMPLETAR] |

Valores sugeridos para la columna: *propio*, *propio con consultas puntuales a la IA*,
*generado por la IA y revisado/modificado por el autor*.

### Cómo se ha verificado lo que propuso la IA

- Todo el código se compila y ejecuta localmente, y se valida con `cargo test`.
- La retropropagación se comprueba contra diferencias centradas, de modo que no se
  confía en que la implementación sea correcta solo porque lo parezca.
- Las ejecuciones son reproducibles (semilla fija) y los resultados se leen de los CSV
  que genera el propio programa.
- Se han detectado fallos en las propias propuestas de la IA, que se corrigieron: por
  ejemplo, un comando de PowerShell para recopilar el código excluyó por error la
  carpeta `src/data/`, y el test de gradiente se entregó sin haber podido
  compilarse. [COMPLETAR: añadir otros casos, si los hubo.]

### Responsabilidad

El autor ha leído, entiende y puede explicar el código entregado, y asume la autoría
y la responsabilidad del proyecto. Las decisiones de diseño, los experimentos y la
interpretación de los resultados que figuran en la memoria son suyos.
[COMPLETAR: referencia a la política de la asignatura sobre el uso de IA, si existe.]

## Dependencias y atribuciones

| Biblioteca | Uso |
|---|---|
| [`ndarray`](https://crates.io/crates/ndarray) 0.16 | Arrays n-dimensionales y producto de matrices |
| [`rand`](https://crates.io/crates/rand) 0.10 | Números aleatorios (inicialización, barajado) |
| [`tempfile`](https://crates.io/crates/tempfile) | Solo en tests: ficheros temporales |

Los algoritmos de propagación, retropropagación, capas, optimizadores y
entrenamiento son implementación propia. Referencias:

- Kingma, D. P. y Ba, J. (2015). *Adam: A Method for Stochastic Optimization*.
- LeCun, Y. et al. (1998). *Gradient-based learning applied to document recognition*.
- [COMPLETAR: fuente utilizada para la técnica im2col, p. ej. apuntes de CS231n, si procede]