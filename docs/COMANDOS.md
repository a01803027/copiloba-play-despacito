# Comandos de CV-DAW

Ejecuta los comandos desde el proyecto en tu Mac. Compila el motor la primera vez y después de cambios en C++.

```bash
cd /Users/HaeJin/DJ
cmake -S realtime -B realtime/build-mac
cmake --build realtime/build-mac --parallel 4
```

## Band · Una persona dirige la banda

```bash
.venv-mac/bin/python -m composer.app --mode camera --play-mode band --style lofi --launch-engine
```

Para usar las tomas grabadas de *quadradinho*, `kakaka` y otros movimientos, carga sus plantillas DTW.

```bash
.venv-mac/bin/python -m composer.app --mode camera --play-mode band --style lofi --dtw-dir datasets/moves --launch-engine
```

Estilos disponibles para `--style` o `--genre` son `lofi`, `latin`, `synthwave`, `dnb` y `unplugged`.

## Limbs · Un instrumento por extremidad

```bash
.venv-mac/bin/python -m composer.app --mode camera --play-mode limbs --launch-engine
.venv-mac/bin/python -m composer.app --mode camera --play-mode limbs --limb-presets nylon_guitar,electric_guitar,rhodes,drums --launch-engine
```

Orden de las cuatro asignaciones: brazo izquierdo, brazo derecho, pierna izquierda, pierna derecha.

Instrumentos disponibles en Limbs son `nylon_guitar`, `electric_guitar`, `rhodes`, `synth` y `drums`.

## Air · Guitarra, piano o batería en el aire

```bash
.venv-mac/bin/python -m composer.app --mode camera --play-mode air --air-instrument guitar --launch-engine
.venv-mac/bin/python -m composer.app --mode camera --play-mode air --air-instrument piano --launch-engine
.venv-mac/bin/python -m composer.app --mode camera --play-mode air --air-instrument drums --launch-engine
```

La guitarra tiene seis cuerdas; el piano usa el mismo teclado para ambas manos.
Para la batería, consulta el [mapa de alturas y pedales](INSTRUMENT_REDESIGN.md).

## Ensemble · Una banda de hasta cuatro personas

```bash
.venv-mac/bin/python -m composer.app --mode camera --play-mode ensemble --ensemble-players 4 --launch-engine
```

Los puestos 1–4 empiezan con congas, guitarra, piano y batería.
Pulsa el número de un puesto y luego **I** para cambiar o intercambiar
instrumentos. Consulta las [asignaciones y sensibilidad](INSTRUMENT_REDESIGN.md).

## Atajos en la ventana

| Tecla | Band, Limbs y Air | Ensemble |
| --- | --- | --- |
| `1`–`5` | Escoge estilo | Usa `1`–`4` para seleccionar un puesto |
| `I` | Siguiente estilo, configuración de extremidades o instrumento Air | Cambia el instrumento del puesto. Si está asignado, intercambia instrumentos |
| `M` | Alterna Band, Limbs y Air | |
| `Z`, `X`, `C`, `V` | Cambia el instrumento de una extremidad en el orden anterior y activa Limbs | |
| `N` / `P` o `]` / `[` | Estilo siguiente o anterior | |
| `T` | Bloquea o libera el tempo | |
| `B` o espacio | Activa o desactiva la base rítmica | |
| `q` | Sale | Sale. También funciona `Esc` |

## Video, simulación y grabación

Sustituye `ruta/al/video.mp4` por tu archivo. Puedes usar cualquiera de los cuatro valores de `--play-mode` con `camera`, `video` o `mock`.

```bash
# Video con detección de varias personas
.venv-mac/bin/python -m composer.app --mode video --video ruta/al/video.mp4 --play-mode ensemble --ensemble-players 4 --launch-engine

# Ensamble simulado de cuatro personas durante 10 segundos
.venv-mac/bin/python -m composer.app --mode mock --play-mode ensemble --ensemble-players 4 --launch-engine --seconds 10

# Grabar una sesión real hasta pulsar q
.venv-mac/bin/python -m composer.app --mode camera --play-mode ensemble --ensemble-players 4 --launch-engine --live-record artifacts/ensayo.wav

# Renderizar un WAV sin dispositivo de audio
.venv-mac/bin/python -m composer.app --mode mock --play-mode ensemble --ensemble-players 4 --launch-engine --offline-audio --seconds 10 --record artifacts/demo-ensamble.wav

# Diagnóstico de banda en vivo con WAV, JSONL y reporte
.venv-mac/bin/python -m composer.app --mode camera --play-mode band --dtw-dir datasets/moves --launch-engine --diagnose 20
```

Usa `--no-window` para correr sin ventana, `--camera 0` para elegir una cámara y `--no-mirror` para desactivar el espejo. Para conectar la playera ESP32 añade `--wearable ble` a un modo individual. `--wearable serial --wearable-port /dev/tu-puerto` usa una conexión USB.

## Moves Lab · Grabar y probar movimientos

```bash
# Grabar 15 ciclos de quadradinho
.venv-mac/bin/python -m composer.moves.lab --record-move quadradinho --clips 15 --clip-seconds 1.2 --countdown 2

# Probar el reconocimiento sin abrir el motor de audio
.venv-mac/bin/python -m composer.moves.lab --dtw-dir datasets/moves

# Auditar el conjunto de tomas
.venv-mac/bin/python -m composer.moves.lab --audit-dataset --dataset-dir datasets/moves
```

Haz el movimiento después de cada cuenta regresiva. En el modo de grabación, **U** deshace la última toma y **q** cierra el laboratorio.

## Referencia de opciones

```bash
.venv-mac/bin/python -m composer.app --help
.venv-mac/bin/python -m composer.moves.lab --help
```
