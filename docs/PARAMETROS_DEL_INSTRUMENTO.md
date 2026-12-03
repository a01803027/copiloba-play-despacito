# Parámetros del instrumento

| Parámetro | Efecto |
| --- | --- |
| `--mode mock`, `--no-window` | Señal sintética y ejecución sin ventana. |
| `--play-mode band/limbs/air/ensemble` | Cambia cómo el cuerpo controla el instrumento en `composer.app`. |
| `--air-instrument`, `--limb-presets` | Elige instrumento, asigna presets a extremidades. |
| `--ensemble-players`, `--live-record` | Configura de 1 a 4 puestos o guarda la mezcla WAV en una sesión con `--launch-engine`. |
| `--ensemble-instruments` | Lista de instrumentos distintos por puesto, por ejemplo `congas,guitar,piano,drums`. |
| `--piano-width`, `--piano-octaves` | Anchura en longitudes de torso (1–4, 2.4 por defecto) y rango de 1–4 octavas (3 por defecto). |
| `--air-sensitivity`, `--air-diagnostics` | Sensibilidad entre 0.5 y 2 para los gestos Air y detalle de cuerda en el HUD de Air. |
| `--dtw-dir`, `--tcn-model` | Usa un directorio de ejemplos DTW o carga pesos TCN exportados. |
| `--pose-backend`, `--npu-model` | Selecciona el backend de visión y el modelo de pose para la ruta STAI o TFLite. |
| `--alsa-device`, `--period-frames`, `--alsa-periods` | Configura PCM y geometría en `composer.app` sobre Linux. |
| `--bpm`, `--stems`, `--samples` | Configura tempo, pistas de remezcla o sonidos de golpe en `composer.performance`. |
| `--offline-audio`, `--record` | Genera un WAV sin abrir un dispositivo físico. En `composer.app` requiere `--launch-engine`. |

Los presets DSP 18 a 23 incluyen piano, guitarras y bajos. El modo de instrumentos acepta nombres de presets. Consulta
`python -m composer.app --help` y `python -m composer.performance --help`
para ver las opciones de cada entrada.
