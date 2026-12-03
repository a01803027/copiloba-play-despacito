# Integración de Agent 1 y Agent 2

## Qué aportó cada rama

| Origen | Aporte y efecto |
| --- | --- |
| `origin/main` hasta `5aeec8e` | Incorporó instrumentos DSP con presets 18–24, nuevos sonidos de percusión, los modos banda, extremidades e instrumentos al aire, y las campanas navideñas. Refinó la calibración de perspectiva, la respuesta en reposo y el control musical con torso y cabeza. Los modos usan los eventos y buses del motor existente. |
| `origin/main` en `a757f18` | Amplió el adaptador de pose STAI para MoveNet y YOLOv8-Pose, incluidos buffers aplanados, cuantización, corrección por franjas del reescalado y ajuste de confianza. Ambos modelos entregan los mismos puntos de pose a la aplicación. La NPU requiere `stai_mpu` de la placa. La inferencia TFLite por CPU usa LiteRT o tflite-runtime. |
| `integrate/instruments-custom-moves` en `cd23d17` | Ya reunía los primeros instrumentos de Agent 1 con `a84bdb0` de Agent 2. Aportó detección de caídas de cadera de quadradinho, perfiles de sonido para movimientos y prioridad por complejidad. El pulso de cadera puede sonar antes de que termine todo el gesto. |
| `stm32mp257-deployment` en `c28cdb0` | Conservaba una rama independiente del trabajo generativo. Aportó ejecución y auditoría en OpenSTLinux, parámetros de ALSA, diagnóstico de xruns y geometría, captura V4L2 y la sesión de golpes, patrones y remezcla de cuatro stems. |

`cv-daw-integracion` local es ancestro de estos trabajos. Su referencia remota
hasta `46bc132` ya está en la historia de `main`. La rama
`integrate/agent1-agent2-stm32` reúne los dos trabajos divergentes mediante
merges. Los cambios sin commit del directorio original se quedaron allí.

## Cómo funciona

La cámara entrega imágenes y el detector localiza articulaciones. Python
observa cómo cambian sus coordenadas 2D y convierte el movimiento en notas,
golpes y ajustes de mezcla. Una cola en memoria compartida transporta esos
eventos a C++20. El motor usa ese reloj para sintetizar, mezclar y repetir
patrones. En Mac entrega el audio a CoreAudio y en STM32 lo entrega a ALSA.

`composer.app` mantiene la visión asíncrona, el compositor generativo, los
perfiles e instrumentos, los modos y la playera BLE. `composer.performance`
ofrece la sesión dedicada a cuatro extremidades, patrones y stems. Ambas
sesiones usan el mismo proceso de audio por ejecución, el mismo adaptador
de pose en STM32 y el mismo IPC ABI v3 de 4544 bytes. Ejecuta una sesión
por vez porque la cola tiene un único productor.

Los `.npz` de `datasets/moves` son ejemplos que puede comparar DTW.
El runtime TCN está implementado y puede cargar pesos exportados, pero la
rama carece de un `models/dance_tcn.npz` distribuido. La prueba de
entrenamiento genera pesos temporales con datos sintéticos.

## Conflictos resueltos

- `README.md` reúne la descripción del instrumento y los accesos a las guías
  de OpenSTLinux.
- `composer/app.py` combina los argumentos del motor para remezcla con las
  opciones de visión, playera BLE y audio generativo existentes.
- `composer/tracker.py` conserva la reducción de resolución para BGR y permite
  reutilizar la entrada RGB. El adaptador de remezcla acepta el backend común
  y excluye profundidad y manos de la cinemática musical.
- `realtime/audio_engine.cpp` conserva los nombres de PCM y períodos de ambas
  interfaces, el modo estricto y el arranque con permisos ordinarios. Agrega
  telemetría del dispositivo y del presupuesto del callback. Las operaciones
  de ALSA, afinidad y bloqueo de memoria quedan fuera del callback DSP.
  Los WAV y el clip histórico que reaparecen con la rama de despliegue son
  recursos de la demo original, con sus dependencias opcionales por separado.

## Verificación

En macOS Apple Silicon se compiló el motor y el puente en Release. La suite
Python registró 94 pruebas correctas y una omitida por falta de `brazo.mp4`.
Pasaron las seis pruebas específicas de STM32 con tensores y runtime simulados.
Para probar el entrenamiento se usaron Python 3.11, TensorFlow 2.20, Keras
3.15 y OpenCV 4.11 en un entorno temporal.

El sandbox bloqueó `shm_open`. Fuera del sandbox, el motor que ya estaba
en ejecución ocupaba `/cv_daw_shm`. La ejecución completa usó una copia
temporal con un nombre POSIX dedicado en C++ y Python, sin cambiar el
nombre utilizado por la rama. Pasaron las siete pruebas CTest, incluidos DSP, IPC del mock, IPC del
compositor, reproducción de patrones y stems, y WAV offline. La prueba
de remezcla registró golpes en las cuatro extremidades y cero comandos
perdidos, inválidos o tardíos. Band, limbs y air emitieron notas y generaron
WAV estéreo a 48 kHz con señal. Los scripts de despliegue pasaron `sh -n`.

## Pendiente en hardware

Falta compilar con el SDK de OpenSTLinux y verificar cámara, modelo NPU,
negociación ALSA, xruns y latencia en la STM32MP257F-DK. La compilación
macOS y las pruebas de WAV se hicieron sin medir salida física.
Consulta [MAC_SETUP.md](../MAC_SETUP.md) para repetir el mock y
[STM32_SETUP.md](../STM32_SETUP.md) para inventariar y calificar la placa.

## Cierre en main

Se incorporó el modo ensamble de hasta ocho músicos, el seguimiento de
puestos en cámara y vídeo, la grabación WAV en vivo y la percusión de
maracas (MIDI 70) en el mismo motor. Se resolvieron dos conflictos adicionales
en `composer/app.py` y `docs/CAPABILITIES.md`. El bucle unificado conserva
la calibración de pose individual, la interfaz RGB de percepción y las
opciones del ensamble.

Se respetaron las cinco eliminaciones intencionales de `body_roll_front`.
Se añadieron 15 ejemplos de `quadradinho` y 10 de `idle`, con sus marcas
de tiempo, etiquetas y características. El archivo [TEST_RESULTS.json](TEST_RESULTS.json)
registra pruebas históricas de `tuve-un-sueno`.

La validación de cierre en macOS obtuvo 98 pruebas Python aprobadas y una
omitida por falta de `brazo.mp4`. Pasaron las siete pruebas CTest con
`/cv_daw_shm` y los cuatro modos en mock con WAV estéreo a 48 kHz.
El ensamble de ocho puestos emitió 144 notas en tres segundos de señal
sintética. MediaPipe entregó poses de 33 puntos en 30 cuadros de `brazo2.mp4`
por cada entrada BGR y RGB. La calificación física y el SDK de OpenSTLinux
siguen pendientes.
