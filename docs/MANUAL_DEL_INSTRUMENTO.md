# Manual del instrumento CV-DAW

Usa `composer.app` para tocar con cámara o `--mode mock` para probar sin ella.
Agrega `--launch-engine` cuando quieras que Python inicie el motor.

- `--play-mode band` usa el cuerpo para dirigir la banda. Las piernas y la
  cadera llevan el pulso, y los brazos moldean la armonía y la melodía.
- `--play-mode limbs` asigna un instrumento a cada extremidad. Prueba
  `--limb-presets piano,nylon_guitar,electric_bass,drums`.
- `--play-mode air` acepta `--air-instrument guitar`, `piano` o `drums`.
  Pulsa **M** para cambiar de modo, **I** para cambiar instrumento o rig y
  **J** para activar o apagar las campanas navideñas.
- `--play-mode ensemble` usa MediaPipe para seguir hasta ocho personas.
  Configura los puestos con `--ensemble-players`. Pulsa un número y luego
  **I** para cambiar el instrumento del puesto.
- Agrega `--dtw-dir datasets/moves` para reconocer movimientos a partir de
  ejemplos grabados y cargar sus perfiles de sonido.

Para tocar sobre una canción separada en pistas, usa `composer.performance`
con `--bpm` y `--stems BATERÍA BAJO VOZ OTROS`. Usa cuatro WAV estéreo de
48 kHz alineados. El motor puede repetir el patrón instrumental y los stems
a tempo fijo. Ejecuta una sola sesión por vez.

Consulta la [guía de Mac](../MAC_SETUP.md) o la [guía de STM32](STM32MP257F_DK.md).
