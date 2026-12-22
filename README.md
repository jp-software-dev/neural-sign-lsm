# NeuralSign-LSM

![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54)
![OpenCV](https://img.shields.io/badge/opencv-%23white.svg?style=for-the-badge&logo=opencv&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-%23FF6F00.svg?style=for-the-badge&logo=TensorFlow&logoColor=white)
![Git](https://img.shields.io/badge/git-%23F05033.svg?style=for-the-badge&logo=git&logoColor=white)
![GitHub](https://img.shields.io/badge/github-%23121011.svg?style=for-the-badge&logo=github&logoColor=white)

Motor de visión por computadora y aprendizaje profundo hecho en Python. Sigue las 21 articulaciones de la mano en tiempo real para traducir el alfabeto de la Lengua de Señas Mexicana (LSM) a texto y voz. El modelo se entrenó con un conjunto propio de **41,753 muestras** capturadas con cámara web (entre 1,378 y 2,331 por letra), y la app ofrece un Modo Libre para traducir en tiempo real y un Modo Juego para practicar.

Es una **aplicación de escritorio**: necesita una cámara web y se ejecuta en tu computadora, no en el navegador. La interfaz y la voz están en español.

## ✨ Funciones

* **Modelo de aprendizaje profundo:** una red neuronal densa (TensorFlow/Keras) clasifica el **alfabeto de la A a la Z** a partir de los puntos de la mano que detecta MediaPipe, con **99.37 % de exactitud en validación sobre sesiones de grabación excluidas del entrenamiento**.
* **Independiente de posición y tamaño:** los puntos se normalizan respecto a la muñeca y la extensión de la mano, así que una seña se reconoce en cualquier parte del cuadro y a distintas distancias de la cámara.
* **Modo Libre (traducción en tiempo real):** suavizado adaptativo (EMA dinámica) y control de estabilidad: una seña se confirma solo cuando se sostiene varios cuadros seguidos por encima de un umbral de confianza.
* **Modo Juego:** juego de deletreo con tres niveles de dificultad y uno aleatorio, multiplicadores por racha, tiempo extra por palabra, pausa y tabla con los 3 mejores puntajes.
* **Asistente de voz:** texto a voz sin conexión (pyttsx3) en un hilo aparte, para que hablar nunca detenga el video.
* **Arquitectura modular:** el motor de IA está separado de la interfaz y los errores se escriben en un archivo de registro.

## 🔬 Cómo funciona

```
Cuadro de cámara ─► MediaPipe Hand Landmarker ─► 21 articulaciones (x, y, z)
                 ─► Normalización (origen en la muñeca + escala de la mano)
                 ─► Red neuronal densa ─► Letra + confianza
                 ─► Control de estabilidad (varios cuadros) ─► Texto en pantalla + voz
```

1. **Seguimiento:** MediaPipe detecta la mano y devuelve 21 puntos por cuadro, suavizados con un filtro EMA adaptativo para reducir el temblor.
2. **Preparación de datos:** las 63 coordenadas se desplazan para que la muñeca sea el origen y se dividen entre la extensión de la mano. Así el modelo aprende la *forma* de la seña, no su posición ni su tamaño en pantalla. El entrenamiento y la inferencia usan la misma función (`src/ai_engine/features.py`).
3. **Clasificación:** una red densa (256 → 128 → 64 neuronas con normalización por lotes, Dropout y regularización L2, y salida softmax de 26 clases) predice la letra.
4. **Confirmación:** una letra se acepta solo si se mantiene por encima del **85 % de confianza durante 5 cuadros seguidos** (`AI_CONFIDENCE_THRESHOLD` y `STABLE_FRAMES_REQUIRED` en `src/config/settings.py`); entonces se muestra y se pronuncia.

## 📊 Desempeño del modelo

El modelo se valida con la **última sesión de grabación de cada letra**, excluida del entrenamiento.

| Métrica | Valor |
| --- | --- |
| Muestras de validación | 12,384 (sesiones excluidas) |
| Exactitud en validación | **99.37 %** |
| F1 macro | 0.99 |
| Clases | 26 (A–Z) |

La mayoría de las letras se acercan al 100 %. Los errores ocurren sobre todo entre señas parecidas, principalmente **J → I**, **K → N** y **V → K**. El reporte por letra y la matriz de confusión están en [`models/training_report_static.txt`](models/training_report_static.txt).

Cómo leer estas cifras:

* Las mismas muestras de validación se usan para elegir la época en la que se detiene el entrenamiento, así que la cifra es algo optimista.
* Después de validar, el modelo que se distribuye se vuelve a entrenar con todos los datos durante ese número de épocas.
* El conjunto de datos no registra quién hizo cada captura, así que la cifra no dice nada sobre su desempeño con otras personas, cámaras o iluminación.

## ⚠️ Limitaciones

* Cada letra se reconoce como una **pose fija**. En las letras que llevan movimiento en LSM (como la J o la Z), el modelo estático no evalúa la trayectoria.
* La letra **Ñ** todavía no está incluida; las palabras que la llevan no aparecen en el juego.
* Solo se reconoce una mano a la vez.

## 🛠 Tecnologías

* **Lenguaje:** Python 3.12
* **Visión por computadora:** OpenCV, MediaPipe (Hand Landmarker)
* **Aprendizaje automático:** TensorFlow / Keras, scikit-learn, NumPy, Pandas
* **Accesibilidad y audio:** pyttsx3 (texto a voz), pygame (efectos de sonido, opcional)

## 🚀 Instalación

1. Clona el repositorio:
   ```bash
   git clone https://github.com/jp-software-dev/neural-sign-lsm.git
   cd neural-sign-lsm
   ```
2. Crea un entorno virtual:
   ```bash
   python -m venv .venv
   ```
3. Actívalo según tu sistema:
   ```bash
   .venv\Scripts\activate        # Windows
   source .venv/bin/activate     # macOS / Linux
   ```
4. Instala las dependencias:
   ```bash
   pip install -r requirements.txt
   ```
5. Ejecuta la app (el modelo entrenado viene incluido en `models/`):
   ```bash
   python src/main.py
   ```

Los efectos de sonido son opcionales y se cargan desde `assets/sounds/` (`tick.wav`, `finish.wav`, `correct.wav`, `incorrect.wav`); sin ellos la app funciona en silencio.

## 🎮 Controles

| Tecla | Acción |
| --- | --- |
| `1` | Modo Libre (traducción en tiempo real) |
| `2` | Modo Juego → elegir dificultad: `1` Fácil, `2` Media, `3` Difícil, `4` Aleatoria, `5` Volver |
| `3` | Mejores puntajes (`B` para borrar, `S` para confirmar) |
| `P` | Pausar o reanudar la partida |
| `4` / `Esc` | Salir (desde el Modo Libre o durante una partida) |
| `Esc` | Volver al menú (selección de dificultad, cuenta regresiva o pausa) |
| `Enter` / `Esc` | Guardar u omitir tu nombre tras un récord nuevo |

Para repetir una letra en el Modo Libre (por ejemplo, «LL»), baja la mano un momento entre las dos señas. En el Modo Juego, las letras dobles (como la «RR» de *PERRO*) se aceptan al sostener la seña otra vez.

## 🧠 Entrenar tu propio modelo

El conjunto de datos **no está incluido en el repositorio**: primero tienes que capturar el tuyo.

1. **Capturar datos** (desde la raíz del proyecto):
   ```bash
   python -m src.ai_engine.data_gather
   ```
   Escribe una letra minúscula (`a`–`z`) para elegir la seña y luego usa las acciones en **mayúscula**: `C` guarda una muestra, `V` guarda una ráfaga de 500, `B` graba una secuencia de movimiento de 30 cuadros y `Q` (o `Esc`) sale. Las muestras se agregan a `data/processed/landmarks.csv`. Si hay imágenes de referencia en `data/reference_images/` (`A.png`, `B.png`, …), se muestran en pantalla.

2. **Entrenar:**
   ```bash
   python -m src.ai_engine.trainer --mode static
   ```
   El entrenador valida con la **última sesión de grabación de cada letra**, escribe el reporte en `models/training_report_static.txt` y después vuelve a entrenar con todos los datos durante el mejor número de épocas. Con `--no-final-fit` se guarda el modelo validado sin volver a entrenar.

Hay un modelo de secuencias experimental con `--mode lstm`. Se guarda aparte como `models/lsm_model_lstm.h5` y se activa con `USE_LSTM_MODEL = True` en `src/config/settings.py`.

## 📂 Estructura del proyecto

```
NeuralSign-LSM/
├── hand_landmarker.task      # Modelo de puntos de la mano de MediaPipe
├── requirements.txt          # Dependencias
├── models/                   # Modelo entrenado, etiquetas, escalador y reporte
├── data/processed/           # landmarks.csv (datos de entrenamiento, sin versionar)
└── src/
    ├── main.py               # Bucle principal, máquina de estados e interfaz
    ├── config/settings.py    # Rutas e hiperparámetros
    ├── ai_engine/
    │   ├── hand_tracking.py  # Seguimiento con MediaPipe y suavizado adaptativo
    │   ├── features.py       # Normalización compartida
    │   ├── data_gather.py    # Herramienta de captura de datos
    │   └── trainer.py        # Entrenamiento, validación y reportes
    ├── modules/              # Lógica del juego, palabras, voz, sonidos y puntajes
    └── utils/logger.py       # Registro de errores (logs/app_errors.log)
```

## 🗺 Plan a futuro

* Reconocimiento de palabras y frases completas.
* Reconocimiento de letras con movimiento (J, K, Ñ, Q, X, Z) con el modelo LSTM.
* Agregar la letra Ñ.

## 👤 Autor

Juan Pablo Mercado Arizmendi
