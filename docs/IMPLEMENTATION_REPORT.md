# Informe de implementación del CV-DAW

El compositor generativo usa una pose 2D compartida entre MediaPipe, MoveNet y
YOLOv8-Pose, un clasificador de movimientos y un árbitro de dos canales. Los
movimientos detallados de cadera pueden emitir microgolpes antes de que
termine una secuencia. El compositor controla armonía, melodía, bajo y batería.
Los modos band, limbs y air usan ese mismo motor de audio.

La entrada de remezcla conserva las pistas WAV a tempo fijo y el grabador
de patrones. Ambas entradas usan el puente C y la memoria POSIX ABI v3.
El motor mezcla y sintetiza fuera de Python. En macOS la salida en vivo
es CoreAudio y en Linux es ALSA.

El [informe de integración](AGENT1_AGENT2_INTEGRATION.md) recoge la procedencia
de los cambios, las pruebas de software y las verificaciones físicas pendientes.
