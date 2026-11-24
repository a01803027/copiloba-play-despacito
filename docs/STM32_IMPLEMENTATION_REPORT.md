# Informe de implementación para STM32MP257F-DK

## Base y alcance

Se comprobó el remoto `a01803027/copiloba-play-despacito` y se actualizó
`origin/cv-daw-integracion` a `c83c0ba` mediante fetch. La copia original
tenía una eliminación local de `pdfcoffee.com_audio-programming-5-pdf-free.pdf`.
La rama `stm32mp257-deployment` se creó en un worktree separado desde la
referencia remota actualizada. El cambio local y las ramas originales se
preservaron.

La revisión `327cffb` había retirado el instrumento integrado en `e0c6ceb`
y sus archivos de percepción. Se recuperó ese instrumento junto al
compositor de baile vigente, en el motor C++ compartido. El CMake de
`realtime/` es el punto de entrada para este motor. Se auditó el CMake
raíz histórico, que construía otro ejecutable, y el informe original en
`e0c6ceb:docs/IMPLEMENTATION_REPORT.md`.

## Cambios por archivo

| Archivos | Cambio y razón |
| --- | --- |
| `BodyTrackingModule.py`, `BrazoIzquierdo.py`, `HandTrackingModule.py`, `requirements.txt`, `brazo2.mp4`, `do2.wav`, `dod2.wav`, `fa2.wav`, `la2.wav`, `mi2.wav`, `re2.wav`, `si2.wav`, `sol2.wav` | Restauración exacta desde `e0c6ceb` del prototipo de Mili y sus recursos, separados del recorrido de la placa. |
| `feature_extractors.py`, `musical_brain.py`, `tflite_model.py` | Restauración exacta de extracción, lógica musical e intérprete opcional. La escala, MIDI, BPM, cuantización y gestos mantienen el código histórico. |
| `composer/performance.py` | Recupera el instrumento y añade opciones de captura y ALSA, métricas de percepción, propagación de fallos del motor y cierre con SIGTERM. |
| `perception_layer.py` | Recupera One Euro y normalización por torso. Negocia captura desde configuración y hace la exposición explícita, con detección de menú y readback. Conserva CPU cuando falla el backend alternativo. |
| `perception/run.py`, `composer/tracker.py` | Recuperan postura y la referencia Solutions. Para instalaciones que solo traen Tasks se usan Pose Lite y Hand Landmarker, con el convenio de lateralidad de la interfaz existente. El launcher histórico para el otro motor quedó en el historial. [Contrato de lateralidad de Hand Landmarker](https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/tasks/python/vision/hand_landmarker.py) |
| `composer/app.py`, `composer/vision/camera.py` | Reutilizan el arranque para ambos controladores y conservan AVFoundation. En Linux pasan PCM, período y opciones RT de forma explícita, y seleccionan V4L2 para cámara o GStreamer para un pipeline. |
| `realtime/audio_engine.cpp`, `realtime/rt_startup.hpp` | ALSA y CoreAudio en la misma implementación. En Linux se exige PCM explícito, se solicitan 128 frames y dos períodos, se informa la negociación y se mantienen 48 kHz y dos canales. Se interceptan errores ALSA de sondeo/escritura y se termina ante un underrun medido. CPU, FIFO y mlock son opt-in. Se añade un contador de render que excede su presupuesto fuera de `processBlock()`. |
| `realtime/CMakeLists.txt`, `realtime/tests/test_performance_ipc.py` | Recuperan en CTest la prueba integrada de cuatro stems, golpes en las cuatro extremidades e IPC. |
| `tests/test_feature_extractors.py`, `tests/test_musical_brain.py`, `tests/test_perception.py`, `tests/test_perception_layer.py` | Recuperan regresiones de rasgos, postura, gestos, escalas, cuantización, filtro y contrato de landmarks. |
| `tools/board-audit.sh`, `tools/build-openstlinux.sh`, `tools/run-stm32.sh` | Inventario sin escritura, build mediante toolchain del SDK y lanzador en primer plano para Linux AArch64. |
| `realtime/cv-daw-engine.service` | Plantilla supervisada con PCM explícito y sin política RT fija. El despliegue inicial usa el lanzador en primer plano. |
| `README.md`, `realtime/README.md`, `docs/SYSTEM_ARCHITECTURE.md`, `docs/target-validation.md` | Referencia a la guía y corrección de supuestos de geometría, prioridad y aislamiento. |
| `STM32_SETUP.md`, `docs/STM32_DEPLOYMENT_PLAN.md`, `docs/STM32_IMPLEMENTATION_REPORT.md` | Procedimiento en español, auditoría y evidencia de esta migración. |

El ABI IPC, `composer/ipc.py`, `realtime/ipc_bridge.hpp`,
`realtime/dsp_primitives.hpp`, `realtime/stem_worker.hpp`, el callback DSP y
la implementación vendorizada de miniaudio conservan su diseño y sus datos.
Las comprobaciones Linux cubren las rutas de render ejecutadas por CTest.

## Pruebas y mediciones

| Entorno | Resultado observado |
| --- | --- |
| macOS ARM64, AppleClang 16, Python 3.14.6 | Compilaron motor con CoreAudio, biblioteca IPC y tests. CTest 7/7. Suite Python 56 casos, uno omitido. |
| Linux AArch64 en Docker, GCC 11.4, Python 3.10.12 | Build con `-mcpu=cortex-a35`, Rubber Band desactivado y ELF AArch64 confirmado. CTest 7/7, incluidos guardas Linux, IPC Python, render WAV y mock con cuatro stems. |
| Lanzador Linux AArch64 en mock offline | 60 cuadros sintéticos y golpes 3/3/3/4 en un segundo. Cero pérdidas, inválidos, eventos tardíos y desbordamientos. |
| Linux AArch64 con libasound2 y PCM virtual `null` | 48 kHz, 2 canales, float32, geometrías 128 × 2 y 256 × 3. Ambas sesiones terminaron con cero XRUN reportados. `null` procesa sin reloj ni periférico físico, por lo que los eventos tardíos del demo y el tiempo de callback de este ensayo no se usan para evaluar estabilidad o latencia. Un PCM inexistente falló en la apertura. |
| Vídeo `brazo2.mp4` en Mac M4, MediaPipe 0.10.21, DSP offline | Solutions: 120/120 cuadros rastreados, 30,0 FPS, percepción media 16,02 ms y máxima 44,66 ms. Tasks forzado: 121/121, 30,02 FPS, media 25,13 ms, máxima 45,31 ms y un golpe. Ambas corridas registraron cero pérdidas, comandos inválidos y desbordamientos de IPC. El vídeo no cubre toda la ejecución gestual. |
| Validación estática | Sintaxis POSIX de los scripts y `git diff --check`. |

La primera ejecución Linux detectó una regresión en el render offline
invocado solo con `--render`. Se corrigió la condición del PCM y se
repitieron las regresiones. El entorno Python 3.14.6 de pruebas carecía de
MediaPipe. Para el vídeo se usó el entorno existente de Python 3.11.18
con MediaPipe 0.10.21. Compilación emitió advertencias del código existente
de miniaudio y de guardas C++ bajo GCC.

## Pendiente de la placa

Revisar imagen, arquitectura y kernel reales, espacio, red, audio y
cámara, toolchain, paquetes y runtime. El binario de Docker usa glibc de
esa imagen y sirve como evidencia de compilación AArch64. La ABI exacta
de OpenSTLinux se comprobará con el SDK asociado y el cargador de la
placa. El estiramiento con Rubber Band, ALSA físico, compatibilidad y
rendimiento del runtime de visión, aceleración NPU y permisos RT quedan
por probar. Falta ejecutar el protocolo de carga sostenida para verificar
menos de 35 ms de movimiento a sonido y cero XRUN físicos.
