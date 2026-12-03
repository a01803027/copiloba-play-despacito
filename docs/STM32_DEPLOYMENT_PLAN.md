# Plan de despliegue del CV-DAW en STM32MP257F-DK

La rama parte de `origin/cv-daw-integracion` en `c83c0ba`. La revisión `327cffb`
retiró el punto de entrada del instrumento y parte del prototipo original.
Recuperamos la ruta de cuatro extremidades de `e0c6ceb` y conservamos
`composer.app` para sus usuarios actuales. El prototipo de Mili, sus módulos y
sus recursos se mantienen autónomos.

## Arquitectura auditada

| Componente | Reutilización y adaptación |
| --- | --- |
| `perception_layer.py`, `feature_extractors.py` | Pose y manos, One Euro, normalización por torso, golpes y rasgos temporales existentes. AVFoundation en macOS, V4L2 o GStreamer en Linux. |
| `musical_brain.py`, `composer/performance.py` | Escalas, MIDI, controles expresivos, presets, mute, looper y volúmenes de cuatro stems; conserva el reloj y la cuantización existentes. |
| `composer/ipc.py`, `realtime/ipc_bridge.hpp` | Memoria compartida POSIX, ABI C consumido por ctypes y cola SPSC. El C++ comprueba tamaño y atomics siempre lock-free en compilación. Falta comprobar permisos, tamaño de `/dev/shm` y funcionamiento entre procesos en la placa. |
| `realtime/audio_engine.cpp`, `dsp_primitives.hpp`, `stem_worker.hpp` | miniaudio selecciona CoreAudio o ALSA en compilación. DSP float32, pools y buffers acotados, y WAV/stems fuera del callback. Los cuatro stems a tempo fijo funcionan sin Rubber Band. El ajuste de tempo requiere Rubber Band 3+ compatible con el sysroot y la imagen. |
| CMake, `MAC_SETUP.md` | El proyecto CMake vigente está en `realtime/`. El CMake raíz histórico construía otro motor. Se usa la configuración de ST para resolver compilador y sysroot y se conserva el flujo de Mac. |
| `docs/SYSTEM_ARCHITECTURE.md`, informe histórico | Se revisó la arquitectura vigente y el contenido de `docs/IMPLEMENTATION_REPORT.md` en `e0c6ceb`. Sus mediciones históricas corresponden al Mac y a ese commit. |

## Estado del hardware

STM32MP257F-DK es una familia de destino documentada por ST. Hay un Starter
Package de OpenSTLinux y un Developer Package asociado. La versión de la imagen
instalada, kernel, capacidad y carga reales, red y SSH, PCM, formatos de cámara,
permisos, Python, toolchain y runtime IA quedan por inventariar. [Distribuciones para el kit](https://wiki.st.com/stm32mpu/wiki/STM32MP257x-DKx_-_software_distributions)
[SDK de OpenSTLinux](https://wiki.st.com/stm32mpu/wiki/SDK_for_OpenSTLinux_distribution)

Para CPU, usar MediaPipe con pose y manos si el paquete se importa y puede
inicializar ambos modelos en el Python de destino. Se conserva la alternativa
TFLite por CPU o con delegado explícito. El grafo esperado admite RGB
`[1,H,W,3]` normalizado a 0–1 y devuelve `[1,33,4]`, `[1,2,21,3]` y
`[1,2]` para pose, manos y confianza. Los archivos `.task` incluidos son
paquetes de MediaPipe. Para usar TFLite con X-LINUX-AI se necesita un grafo
compatible que mantenga detector, ROI, seguimiento, visibilidad y lateralidad.
Validar salida con secuencias etiquetadas, operadores delegados, tiempo de
inferencia y trazas del runtime. Cargar una biblioteca o completar una inferencia
puede dejar operadores en CPU. [X-LINUX-AI para OpenSTLinux](https://wiki.st.com/stm32mpu/wiki/X-LINUX-AI_Starter_package)

## Puertas de validación

| Etapa | Evidencia para avanzar |
| --- | --- |
| A. Inventario | Inicio de OpenSTLinux y sesión local o SSH comprobados. Salida del preflight retenida. |
| B. DSP offline | ELF AArch64, intérprete y bibliotecas resueltos. Pruebas deterministas de DSP y guardas RT en la placa. |
| C. ALSA | Audio audible y PCM identificado. Registrar formato, frecuencia, canales, período y número de períodos efectivos. |
| D. IPC | Mock Python y motor offline. Confirmar comandos consumidos, tiempos, pérdidas y compatibilidad del ABI. |
| E. Cámara | Validar nodo, sensor, formatos, controles y tasa sostenida capturando frames. |
| F. Percepción | Persona completa en cuadro. Verificar torso, manos izquierda/derecha, oclusiones y tasa de inferencia sostenida con pose y manos. |
| G. Instrumento | Probar los cuatro golpes, simultaneidad, escalas, presets, mute, loop y cuatro stems alineados. |
| H. RT | Medir bajo carga de cámara y DSP: CPU, fallos de página, máximos de callback, XRUN, pérdidas IPC y latencia física. |

A 48 kHz, 128 frames equivalen a 2,67 ms. La cola del dispositivo, fase y
exposición de cámara, inferencia y cuantización suman latencia. Una ventana de
cuantización que difiere golpes puede superar el objetivo de 35 ms con ciertos
gestos. Medir golpes inmediatos y cuantizados por separado y conservar los
mapeos y la sincronización mientras se caracteriza el resultado. Si el objetivo
incluye un máximo estricto con cuantización, resolver ese criterio antes de
cambiar la política musical.

Empezar con la política normal y sin fijar CPU. Probar `SCHED_FIFO`, afinidad
y `mlockall` individualmente, con permisos medidos y comparando resultados.
El FPCR de AArch64 activa FZ en el hilo de audio y conserva el resto de bits.
Evaluar RT throttling, IRQs y temperatura antes de plantear aislamiento,
prioridad 90 o cambios de kernel. Los cambios del sistema requieren aprobación.
Ver [protocolo de validación](target-validation.md).
