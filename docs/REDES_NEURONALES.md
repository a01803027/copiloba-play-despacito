# Redes neuronales del CV-DAW

Auditoría de `main` en el commit `28b160d`. Se inspeccionaron el código, los paquetes de modelos y el contenido de las grabaciones. La auditoría no ejecutó inferencia en hardware.

## Qué modelos están disponibles

| Modelo o interfaz | Pesos y código de carga | Entrada y salida | Uso y procesador |
| --- | --- | --- | --- |
| **MediaPipe Pose Lite y Full** | Pesos incluidos en `models/pose_landmarker_lite.task` y `models/pose_landmarker_full.task`. Cada paquete contiene un detector corporal y un estimador de articulaciones. [`resolve_pose_model` y `PoseTracker`](../composer/tracker.py). | Imagen BGR convertida a RGB y marca de tiempo de vídeo. Devuelve 33 puntos `(x, y, z, visibilidad)` por pose. | Es el backend habitual de `composer.app` en Mac. Lite es el predeterminado y Full se selecciona con `--pose-model full`. Ensemble solicita varias poses. Se usan los valores predeterminados de MediaPipe para inferencia en el host, sin un delegado GPU ni NPU configurado en CV-DAW. |
| **MediaPipe Hands** | `models/hand_landmarker.task` contiene el detector y el estimador de articulaciones. [`MediaPipeBackend`](../perception/run.py) carga Pose y Hands mediante Tasks cuando la instalación carece de `mp.solutions`. Si Solutions está disponible usa los modelos del paquete instalado. | Imagen RGB. Devuelve hasta dos manos con 21 puntos `(x, y, z)` cada una y su lateralidad. | Se usa con el backend de referencia de `composer.performance`, que es su ruta predeterminada de cámara en Mac. La aplicación generativa, incluido ensemble, usa pose corporal. Hands usa la configuración predeterminada de MediaPipe en el host. |
| **MoveNet SinglePose** | Requiere pesos externos. [`StaiMpuPoseTracker` y `TfliteMoveNetPoseTracker`](../composer/vision/pose_backend.py) cargan el modelo. | RGB redimensionado al tamaño del tensor. Devuelve 17 puntos COCO `(y, x, confianza)`, normalmente en `[1,1,17,3]`. | Opción de pose individual con `stai-npu` o `movenet-tflite`. STAI solicita aceleración en la NPU. LiteRT o tflite-runtime se invocan sin delegado explícito para la ruta CPU. |
| **YOLOv8-Pose** | Requiere pesos externos. Los mismos backends identifican el tensor y aplican [`_detect_pose_arch` y `_decode_yolov8_pose_output`](../composer/vision/pose_backend.py). | RGB redimensionado con márgenes para conservar la proporción. Produce 56 valores por candidato, con cuatro coordenadas de caja, una puntuación y 17 tríos de articulación. El decodificador elimina cajas redundantes y elige la pose principal. | Opción externa para STAI o TFLite. La ruta de CPU conserva el nombre `movenet-tflite` aunque también puede decodificar YOLOv8-Pose. |
| **TCN de movimientos** | Arquitectura y entrenamiento en [`build_keras_tcn` y `train_and_export`](../ml/train_move_net.py). Inferencia en [`NumpyTcnModel` y `TemporalMoveClassifier`](../composer/moves/tcn_runtime.py). No se distribuye un checkpoint entrenado. | Ventana remuestreada de vectores de pose de 24 variables. Dos convoluciones temporales, agregación y capas densas producen probabilidades por clase. El clasificador temporal puede emitir un `MoveEvent`. | Opción de `composer.app` y Moves Lab con `--tcn-model`, o con `models/dance_tcn.npz` si existe. El instrumento ejecuta la TCN con NumPy en CPU. |
| **Grafo externo TFLite de pose y manos** | [`TFLiteSkeletonBackend`](../perception_layer.py) y [`TFLiteModel`](../tflite_model.py) cargan grafos compatibles. No se distribuyen arquitectura ni pesos para esta interfaz. | RGB normalizado a `[0,1]`, con forma `[1,H,W,3]`. Salidas `[1,33,4]` de pose, `[1,2,21,3]` de manos y `[1,2]` de presencia. | Opción de `composer.performance --pose-model ARCHIVO.tflite`. Usa CPU o un delegado indicado con `--pose-delegate`. La aceleración depende del grafo, el delegado y el equipo. |
| **Clasificador externo de groove TFLite u ONNX** | [`GrooveModel` y `SlowTemporalExtractor`](../feature_extractors.py). No se incluye un grafo, pesos ni una arquitectura concreta. | Ventana `[1,30,36]` de componentes de velocidad. Devuelve cuatro puntuaciones para rebote, fluidez, staccato y reposo. El extractor las convierte en probabilidades. | Opción de `composer.performance --groove-model ARCHIVO`. ONNX Runtime selecciona explícitamente CPU. TFLite usa CPU o un delegado indicado con `--delegate`, con retorno a CPU si falla la inicialización. En ausencia de modelo, el groove se estima con reglas. |

Los tres paquetes MediaPipe contienen **seis binarios TFLite distintos**. Se inspeccionaron los miembros de cada paquete y se compararon sus SHA-256. Lite y Full son variantes de Pose. Seis binarios diferentes no demuestran seis arquitecturas diferentes ni que se ejecuten todos en cada cuadro. Los componentes históricos [BodyTrackingModule](../BodyTrackingModule.py) y [HandTrackingModule](../HandTrackingModule.py) también usan MediaPipe Solutions y sus modelos instalados.

Los **40 archivos .npz versionados son grabaciones**. Contienen `features`, `label` y `timestamps`, con 24 valores por muestra. Hay 15 de quadradinho, 15 de kakaka y 10 de idle. Un archivo de pesos TCN tendría claves como `conv1_w`, `conv2_w`, `dense1_w` y `classes`. El entrenamiento puede exportar la misma TCN en NumPy, Keras y TFLite FP32 o INT8. La aplicación usa la exportación NumPy.

TFLite y ONNX son formatos capaces de almacenar grafos de distintos tipos. El repositorio carece de archivos autónomos .tflite, .onnx y pesos PyTorch versionados. [`requirements.txt`](../requirements.txt) menciona Ultralytics. La ruta YOLO de CV-DAW usa STAI o el intérprete TFLite. No se encontró una llamada de inferencia PyTorch en el instrumento.

## De la imagen al sonido

1. [`LatestCamera` y `AsyncPoseWorker`](../composer/vision/camera.py) entregan la última imagen y hacen la inferencia de pose en un hilo de trabajo de `composer.app`. El modo mock genera características sintéticas y evita la cámara y la inferencia.
2. [`coco17_to_mediapipe33`](../composer/vision/pose_backend.py) coloca los 15 puntos COCO que usa el instrumento en una estructura de 33 entradas. La cinemática trabaja con las coordenadas 2D.
3. [`PoseSanitizer`](../composer/moves/sanitizer.py) y [`FeatureExtractor`](../composer/kinematics/body.py) filtran la pose y calculan características. Tier 1 produce candidatos por reglas. Tier 2 puede comparar secuencias con DTW mediante `--dtw-dir datasets/moves` o evaluar la TCN con pesos. [`MoveArbiter`](../composer/moves/arbiter.py) resuelve prioridades y emite los movimientos aceptados.
4. [`PerformanceController`](../composer/modes/router.py) aplica el modo musical seleccionado. En banda, [`Composer`](../composer/brain.py) convierte el movimiento en notas y controles que llegan por [IPC POSIX](../composer/ipc.py) al [motor C++20](../realtime/audio_engine.hpp). La remezcla usa su [propio conjunto de reglas](../musical_brain.py) y el mismo motor.

## Algoritmos que funcionan sin redes neuronales

| Componente | Qué calcula |
| --- | --- |
| [DTW](../composer/moves/dtw.py) | Alinea en el tiempo dos secuencias de distinta velocidad mediante costos de distancia. Compara ejemplos grabados y aplica umbrales. |
| [Filtros One Euro](../composer/moves/sanitizer.py) y [filtro de remezcla](../perception_layer.py) | Suavizan cambios de coordenadas y adaptan el corte según la rapidez del movimiento. |
| [Cinemática](../composer/kinematics/body.py) y [detección de golpes](../feature_extractors.py) | Calculan velocidades y aceleraciones a partir de diferencias temporales. Detectan golpes mediante velocidad, frenado, visibilidad y tiempos de rearme. |
| [Gestos Tier 1](../composer/moves/recognizer.py), [postura de mano](../perception/run.py) y [subfases de cadera](../composer/moves/subphase.py) | Aplican geometría, correlaciones, umbrales y estados. Los microgolpes de quadradinho pueden dispararse sin configurar DTW ni TCN. |
| [Cerebro musical](../composer/brain.py) | Aplica reglas de compás, escala, armonía, cuantización y estados. Estas reglas determinan la respuesta musical a una pose o un evento de movimiento. |
| [Síntesis y mezcla DSP](../realtime/audio_engine.hpp) | Convierte notas y controles en muestras PCM mediante osciladores, muestras, filtros, envolventes y mezcla. |

## STM32MP257F-DK y VeriSilicon

- **Ruta implementada.** [`create_pose_backend` y `StaiMpuPoseTracker`](../composer/vision/pose_backend.py) abren el archivo externo mediante `stai_mpu_network(..., use_hw_acceleration=True)`. La ejecución pasa por `set_input`, `run` y `get_output`. El host prepara RGB, tamaño, formato y cuantización, y después interpreta y normaliza la salida.
- **Pesos compatibles.** El código contempla MoveNet SinglePose y YOLOv8-Pose. Acepta un archivo explícito y puede buscar modelos .nb o .tflite en los directorios de modelos de `/usr/local/x-linux-ai/pose-estimation` y `/usr/local/demo-ai/pose-estimation`. El repositorio no distribuye esos pesos ni confirma qué está instalado en una placa concreta.
- **Selección.** `--pose-backend stai-npu` pide STAI directamente. Con `auto` y sin archivo explícito, el código intenta MediaPipe primero y busca STAI si falla la importación. Con un archivo explícito y `auto`, intenta STAI y usa el intérprete CPU si falta el módulo STAI. La ruta de cámara ensemble usa MediaPipe multipose.
- **Evidencia.** [Las pruebas STM32](../tests/test_phase4_stm32.py) inyectan redes simuladas mediante `network_override` para evaluar la adaptación de tensores MoveNet y YOLOv8-Pose. El argumento de aceleración y el mensaje `[STAI-NPU]` indican la ruta solicitada. No hay evidencia registrada que confirme la ejecución física de los grafos en la NPU.
- **Pendiente.** Comprobar en la placa el modelo y el acelerador activos, la tasa sostenida, la cámara y la latencia con ALSA. La exportación INT8 de la TCN está implementada. Su ejecución en el instrumento sigue en CPU y el exportador no la conecta a VeriSilicon.

## Resumen para la exposición

Hay **dos familias con pesos distribuidos**, MediaPipe Pose y MediaPipe Hands, en **tres paquetes con seis binarios TFLite distintos**. La aplicación generativa usa Pose Lite por defecto con la cámara de Mac. Hands se usa en la ruta de percepción de remezcla que lo carga.

**MoveNet, YOLOv8-Pose y la TCN** son tres opciones neuronales concretas que requieren pesos externos o entrenamiento. También hay **dos interfaces para grafos externos**, pose con manos y groove, sin redes adicionales concretas distribuidas. La NPU está contemplada en el código y su uso físico sigue por verificar.
