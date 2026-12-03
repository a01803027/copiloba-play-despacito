# Comandos de CV-DAW

Ejecuta los comandos desde el proyecto en tu Mac. Compila el motor la primera vez y después de cambios en C++.

```bash
cd /Users/HaeJin/DJ
cmake -S realtime -B realtime/build-mac
cmake --build realtime/build-mac --parallel 4
```

## Band · Una persona dirige la banda

```bash
.venv-mac/bin/python -m composer.app --mode camera --play-mode band --style house --launch-engine
```

Para usar las tomas grabadas de *quadradinho*, `kakaka` y otros movimientos, carga sus plantillas DTW.

```bash
.venv-mac/bin/python -m composer.app --mode camera --play-mode band --style house --dtw-dir datasets/moves --launch-engine
```

Estilos disponibles para `--style` o `--genre`: `ambient`, `house`, `lofi`, `latin`, `synthwave`, `dnb`, `unplugged` y `funk_band`.

## Limbs · Un instrumento por extremidad

```bash
.venv-mac/bin/python -m composer.app --mode camera --play-mode limbs --launch-engine
.venv-mac/bin/python -m composer.app --mode camera --play-mode limbs --limb-presets piano,electric_guitar,electric_bass,drums --launch-engine
```

Orden de las cuatro asignaciones: brazo izquierdo, brazo derecho, pierna izquierda, pierna derecha.

Instrumentos disponibles: `piano`, `nylon_guitar`, `steel_guitar`, `electric_guitar`, `electric_bass`, `upright_bass`, `drums`, `latin_perc`, `rhodes`, `synth` y `christmas_bells`.

## Air · Guitarra, piano o batería en el aire

```bash
.venv-mac/bin/python -m composer.app --mode camera --play-mode air --air-instrument guitar --launch-engine
.venv-mac/bin/python -m composer.app --mode camera --play-mode air --air-instrument piano --launch-engine
.venv-mac/bin/python -m composer.app --mode camera --play-mode air --air-instrument drums --launch-engine
```

- **Guitarra.** Elige el acorde con la altura de la mano izquierda y rasguea con la derecha.
- **Piano.** Toca hacia abajo con ambas manos. Agáchate para sostener las notas.
- **Batería.** Golpea hacia abajo con las manos. Las piernas controlan los pedales.

Añade `--christmas` para activar el efecto navideño al iniciar en los modos individuales.

## Ensemble · Una banda de hasta ocho personas

```bash
.venv-mac/bin/python -m composer.app --mode camera --play-mode ensemble --ensemble-players 8 --launch-engine
```

`--ensemble-players` admite de 1 a 8 y el valor predeterminado es 4. En la vista espejo, si todos entran juntos, los puestos arrancan de izquierda a derecha con guitarra, batería, maracas, bajo, piano, congas, cencerro y cascabeles. Los números sobre la imagen identifican los puestos. La detección multipersona usa MediaPipe.

## Atajos en la ventana

| Tecla | Band, Limbs y Air | Ensemble |
| --- | --- | --- |
| `1`–`8` | Escoge estilo | Selecciona un puesto habilitado |
| `I` | Siguiente estilo, configuración de extremidades o instrumento Air | Cambia el instrumento del puesto. Si está asignado, intercambia instrumentos |
| `M` | Alterna Band, Limbs y Air | |
| `Z`, `X`, `C`, `V` | Cambia el instrumento de una extremidad en el orden anterior y activa Limbs | |
| `N` / `P` o `]` / `[` | Estilo siguiente o anterior | |
| `J` | Activa o desactiva el efecto navideño | |
| `T` | Bloquea o libera el tempo | |
| `B` o espacio | Activa o desactiva la base rítmica | |
| `q` | Sale | Sale. También funciona `Esc` |

## Video, simulación y grabación

Sustituye `ruta/al/video.mp4` por tu archivo. Puedes usar cualquiera de los cuatro valores de `--play-mode` con `camera`, `video` o `mock`.

```bash
# Video con detección de varias personas
.venv-mac/bin/python -m composer.app --mode video --video ruta/al/video.mp4 --play-mode ensemble --ensemble-players 8 --launch-engine

# Ensamble simulado de ocho personas durante 10 segundos
.venv-mac/bin/python -m composer.app --mode mock --play-mode ensemble --ensemble-players 8 --launch-engine --seconds 10

# Grabar una sesión real hasta pulsar q
.venv-mac/bin/python -m composer.app --mode camera --play-mode ensemble --ensemble-players 8 --launch-engine --live-record artifacts/ensayo.wav

# Renderizar un WAV sin dispositivo de audio
.venv-mac/bin/python -m composer.app --mode mock --play-mode ensemble --ensemble-players 8 --launch-engine --offline-audio --seconds 10 --record artifacts/demo-ensamble.wav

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
