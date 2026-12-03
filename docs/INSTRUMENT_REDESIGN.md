# Rediseño local de instrumentos CV-DAW

Las instrucciones de prueba con cámara están en [MAC_SETUP.md](../MAC_SETUP.md).
El rediseño conserva el reloj de audio, los cuatro buses, CoreAudio, ALSA y
el ABI v3 de memoria compartida. Los controladores de Air y Ensemble usan
puntos compartidos en 2D. El tamaño del torso convierte píxeles a unidades
corporales antes de calcular cruces, posiciones y velocidades.

## Guitarra Air

La mano izquierda selecciona una de seis tríadas diatónicas con su altura.
El HUD muestra la tónica y la calidad correspondientes a las notas enviadas
al motor, por ejemplo Dm, G o Am. La mano derecha cruza seis cuerdas situadas
entre 0.12 y 1.02 longitudes de torso por debajo de los hombros. La zona mide
1.9 longitudes de torso de ancho y la separación vertical es 0.18. Puedes
cruzar una cuerda o rasguear varias en ambos sentidos. En un cuadro con
varios cruces, los eventos conservan el orden del gesto.

Cada cuerda exige atravesar un margen de 0.023 longitudes de torso y tiene
75 ms de espera antes de otro disparo. Inclinar el torso en Air individual
cambia a guitarra eléctrica y dobla las notas. La sentadilla acorta la
duración. `--air-diagnostics` muestra el número de la última cuerda emitida.

## Piano Air

Las dos manos usan un solo teclado cromático. Para cada muñeca se suma
su distancia horizontal al hombro correspondiente y el desplazamiento de
ese hombro respecto al centro de ambos hombros. El resultado es una sola
coordenada horizontal para el cuerpo. La vista espejo transforma las
coordenadas al mismo sentido que ve el músico.

A la izquierda están los graves y a la derecha los agudos. Al cruzar las
manos, cada una toca la nota de su nueva posición. Un golpe descendente
dispara la tecla. La mano tiene que volver a subir para rearmarse.
El HUD muestra las notas que el controlador mantiene activas. La sentadilla
mantiene cada nota hasta 2.6 s. Ajusta `--piano-width` en longitudes de
torso (2.4 por defecto, intervalo 1–4) y `--piano-octaves` (1–4, 3 por defecto).

## Batería Air

El brazo anatómico determina la columna aunque cruces las manos. La nariz,
los hombros y la longitud del torso sitúan las fronteras de altura. Con la
cara oculta se usa una altura relativa de respaldo. Cada brazo tiene una
banda de histéresis de 0.055 longitudes de torso.

| Altura | Brazo izquierdo | Brazo derecho |
| --- | --- | --- |
| Alta, zona de la cara | Crash (49) | Ride (51) |
| Media, zona del hombro | Tom alto (48) | Tom medio (45) |
| Baja, debajo de los hombros | Tarola (38) | Tom de piso (41) |

Mantén la mano quieta para preparar la altura. Haz un movimiento descendente
y frena dentro de la zona. La velocidad máxima antes del frenado controla
la intensidad. Tras el golpe, levanta la mano para rearmarla. Cada brazo
tiene un mínimo de 110 ms entre golpes. Al perder la muñeca se borra su
historial, de modo que volver a entrar en el cuadro no dispara un golpe.

El tobillo derecho controla el bombo (36) y el izquierdo el hi-hat (42).
Empieza con ambos pies apoyados y visibles. Levanta ligeramente un pie,
vuelve a apoyarlo y repite. El gesto funciona en el aire. El HUD lista las
seis piezas y los dos pedales, y destaca la última activación.

## Ensemble y Limbs

Ensemble admite cuatro puestos. `--ensemble-instruments` configura un
instrumento distinto para cada puesto en orden. Los valores son `congas`,
`guitar`, `piano` y `drums`. Pulsa **1–4** y luego **I** para cambiar o
intercambiar instrumentos. El HUD muestra número e instrumento.
Una oclusión breve reserva el puesto 0.85 s y borra el historial de golpe.
El seguimiento predice la posición del torso; los cruces prolongados pueden
intercambiar identidades.

Guitarra, piano y batería ejecutan los mismos controladores de Air con
estado independiente por puesto. Las congas conservan sus golpeos y
articulaciones. La guitarra de Ensemble conserva su sonido de cuerdas de
acero, y los pedales de batería quedan a cargo del puesto de batería.
El motor asigna guitarra, piano, congas y batería a los buses 0, 1, 2 y 3.
Hay 12 voces por bus en Mac y 8 por bus en Cortex-A35. La implementación
multipose usa MediaPipe. Los backends STM32 de pose individual siguen
disponibles para Air, Limbs y Band.

En Limbs quedan `nylon_guitar`, `electric_guitar`, `rhodes`, `synth` y
`drums`. Se retiraron las asignaciones de piano, guitarra de acero, bajo
eléctrico, contrabajo, percusión latina y xmas. Los instrumentos compartidos
siguen disponibles en los otros modos que los usan. Se retiraron Dream
Ambient, Melodic House y Live Funk & Rock Band. Los cinco estilos restantes
se descubren desde sus JSON. Se retiraron el modo navideño, su tecla, su
bandera, su preset y la percusión estacional.

`--air-sensitivity` cambia el umbral de velocidad de Air y de los
controladores Air de Ensemble. El valor inicial es 1. Un valor mayor
facilita disparar con movimientos suaves. Si se cuelan eventos, baja el
valor. El ajuste acepta 0.5–2. Las congas conservan su umbral propio.

## Audio y alcance de las pruebas

La síntesis de kits genera muestras de ataque al arrancar. El bombo tiene
un transitorio de maza más marcado y una caída de graves más larga. La
tarola combina parche, bordonera y un ataque corto. Los toms usan modos de
membrana amortiguados. Crash y ride separan ataque, resonancia y cola.
La curva de velocidad actúa por voz y la saturación suave actúa en el bus
de batería. El nivel maestro sigue usando su protección previa.

La verificación sintética cubre cruces de piano, acordes y cuerdas de
guitarra, las seis combinaciones de batería, ambos pies, oclusión,
histéresis y enrutamiento de los cuatro puestos. La interacción física con
cámara, la escucha subjetiva y la validación de la placa STM32 requieren
una sesión en el equipo.

### Resultados locales en Mac Apple Silicon

Pasaron 102 pruebas Python y 7 de 7 pruebas CTest. Se omitió una prueba
Python por falta del archivo de vídeo `brazo.mp4`. CTest verificó el
motor C++, el IPC, la remezcla y el render WAV. CoreAudio abrió la salida
estéreo a 48 kHz con bloques de 128 muestras y completó 391 callbacks
durante una prueba silenciosa sin exceder su presupuesto. Esa prueba
no mide latencia desde la cámara ni rendimiento con cuatro personas.

Se envió el mismo patrón de percusión al binario anterior y al rediseñado,
con golpes aislados y un tramo de golpes superpuestos. Los valores son
fracciones de escala completa en WAV estéreo de 48 kHz.

| Render | Pico | RMS |
| --- | ---: | ---: |
| Batería anterior | 0.66592 | 0.09464 |
| Batería rediseñada | 0.61606 | 0.09653 |

Los WAV y las mediciones por pieza están en `artifacts/instrument-redesign/`.
En ese directorio también quedaron pruebas sintéticas de Air guitarra,
Air piano, Air batería, Limbs y Ensemble. Todos los WAV emitieron señal
sin clipping digital ni errores de IPC en esas pruebas.
