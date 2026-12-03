# CV-DAW en STM32MP257F-DK

Ejecuta una orden por vez y comprueba su salida antes de avanzar. Las órdenes
marcadas **placa** se ejecutan en su consola o dentro de la sesión SSH. Las
marcadas **host** se ejecutan en el equipo de desarrollo. Los nombres en
mayúscula como `USUARIO` y `IP` son valores que debes sustituir.

## A. Arranque, acceso e inventario

1. Confirma el modelo impreso en la placa. Conecta alimentación y arranca el
   medio de OpenSTLinux que ya tenga preparado. Abre la consola local con
   pantalla y teclado o la consola serie indicada por ST para el kit. Si está
   sin imagen, identifica el Starter Package para **STM32MP257F-DK** y el medio
   de arranque según la documentación de esa versión. Confirma el medio a
   escribir antes de autorizar una instalación. [Distribuciones oficiales para el kit](https://wiki.st.com/stm32mpu/wiki/STM32MP257x-DKx_-_software_distributions)
2. **Placa**. La primera orden lee la identificación de la distribución. Espera
   campos como `ID`, `VERSION` y `PRETTY_NAME`. Guarda las líneas completas.

   ```sh
   cat /etc/os-release
   ```
3. Conecta Ethernet a la misma red del host. **Placa**. `ip -br addr` muestra
   interfaces y direcciones en formato breve. Usa la IP de la interfaz activa.

   ```sh
   ip -br addr
   ```
4. **Host**. SSH usa el usuario de la imagen y la IP del paso anterior. Verifica
   la huella de la máquina por un canal conocido. Espera un prompt de la placa.
   Si no hay listener SSH, sigue con la consola y comprueba `ss -lnt`.

   ```sh
   ssh USUARIO@IP
   ```
5. **Host**, desde el repositorio. Envía el script por entrada estándar a
   `sh -s` del equipo remoto. La salida identifica kernel y arquitectura,
   CPUs, memoria y disco, red, tarjetas y PCM, formatos y controles por nodo,
   bibliotecas, herramientas, módulos importables y permisos RT. Los avisos
   de herramienta ausente forman parte del inventario.

   ```sh
   ssh USUARIO@IP 'sh -s' < tools/board-audit.sh
   ```

   Con una copia del repositorio en la placa, `sh tools/board-audit.sh` genera
   el mismo inventario desde la consola local. Espera `aarch64` y contrasta
   el modelo con el impreso en la placa. Para identificar la imagen exacta,
   coteja también el nombre y manifiesto del artefacto con el que arrancó.

## B. SDK, dependencias y DSP offline

En un host Linux compatible con el SDK de ST, selecciona el Developer Package
de la **misma release y variante** que la imagen. Si su SDK es x86-64, usa un
host Linux x86-64 compatible, remoto si trabajas desde Apple Silicon. Instala
el SDK con el instalador oficial según ST. El sysroot aporta headers y
bibliotecas objetivo. [Instalación del SDK para STM32MP257x-DK](https://wiki.st.com/stm32mpu-ecosystem-v6/wiki/Getting_started/STM32MP2_boards/STM32MP257x-DK/Develop_on_Arm_Cortex-A35/Install_the_SDK)

1. **Host Linux**. Carga el script de entorno de tu instalación en la terminal
   donde vas a compilar. Sustituye la ruta de ejemplo. Espera que se definan
   `CXX` y `SDKTARGETSYSROOT`.

   ```sh
   . /ruta/al/SDK/environment-setup-cortexa35-ostl-linux
   ```
2. **Host Linux**, desde el repositorio. El script configura CMake con el
   toolchain Yocto del SDK, activa Cortex-A35 y construye tres artefactos.
   Espera `cv-daw-engine`, `libcv_daw_ipc.so` y `cv-daw-rt-tests`.

   ```sh
   sh tools/build-openstlinux.sh
   ```

   Para stems a tempo fijo usa la configuración inicial. Si necesitas
   estiramiento, comprueba que `pkg-config --modversion rubberband` informe
   3.0 o superior **en el SDK cargado**. La orden
   `CV_DAW_WITH_RUBBERBAND=ON sh tools/build-openstlinux.sh` religa el motor
   con esa biblioteca. Debe estar también en la imagen de destino. Si falta,
   usa un SDK y paquetes generados para esa release o detén esa variante.

3. **Host Linux**. Inspecciona el ELF y su intérprete con `readelf`. Las
   opciones `-h`, `-l` y `-d` muestran cabecera, segmentos y dependencias.
   Espera `AArch64`, un cargador Linux y bibliotecas de la ABI objetivo.

   ```sh
   readelf -h -l -d realtime/build-stm32/cv-daw-engine
   ```
4. **Host Linux**. Empaqueta el árbol versionado de la rama de despliegue y
   los tres binarios en un archivo. `git archive` usa el commit local.
   `tar -rf` añade binarios conservando sus rutas. `scp` copia al home de
   la placa por SSH. Espera transferencia completa. Si el servidor solo
   soporta el protocolo SCP clásico, vuelve a intentar con `scp -O`.

   ```sh
   git archive --format=tar -o /tmp/cv-daw-stm32.tar HEAD
   tar -rf /tmp/cv-daw-stm32.tar realtime/build-stm32/cv-daw-engine realtime/build-stm32/libcv_daw_ipc.so realtime/build-stm32/cv-daw-rt-tests
   scp /tmp/cv-daw-stm32.tar USUARIO@IP:~/
   ```
5. **Placa**. Crea un directorio nuevo para evitar sobrescribir un despliegue
   anterior. Entra y extrae el archivo. `ldd` enumera las bibliotecas
   resueltas. Espera rutas válidas para ambos binarios y ninguna entrada
   `not found`. ALSA se carga dinámicamente y se verifica aparte.

   ```sh
   mkdir ~/cv-daw-stm32
   cd ~/cv-daw-stm32
   tar -xf ~/cv-daw-stm32.tar
   ldd realtime/build-stm32/cv-daw-engine realtime/build-stm32/libcv_daw_ipc.so
   ```
6. **Placa**. Ejecuta el binario de pruebas. Espera un código de salida cero
   tras los tests de colas, audio y guardas. El script Python ejecuta un render
   determinista y comprueba 384 000 frames, 48 kHz estéreo y amplitud. Su
   salida incluye ruta del WAV, pico y RMS.

   ```sh
   ./realtime/build-stm32/cv-daw-rt-tests
   python3 realtime/tests/test_wav.py realtime/build-stm32/cv-daw-engine artifacts/dsp-audition.wav
   ```

Si el SDK aún no está disponible y el inventario confirma compilador C++20,
CMake y Python en la placa, la alternativa nativa consiste en ejecutar
`cmake -S realtime -B realtime/build-stm32 -DCMAKE_BUILD_TYPE=Release -DCV_DAW_CORTEX_A35=ON -DCV_DAW_WITH_RUBBERBAND=OFF`
para generar el árbol de construcción y
`cmake --build realtime/build-stm32 --parallel 2` para producir los mismos
tres archivos. Usa un directorio de compilación nuevo al cambiar de SDK.

## C. ALSA

**Placa**. `aplay -l` lista las tarjetas y los dispositivos físicos.
`aplay -L` lista los nombres PCM disponibles. Elige una salida que
corresponda a los altavoces o audífonos conectados y empieza con volumen bajo.
`ldconfig -p` lista bibliotecas registradas y permite buscar `libasound.so.2`
si falla la apertura. Algunas imágenes omiten herramientas de diagnóstico.

```sh
aplay -l
aplay -L
ldconfig -p
```

**Placa**. `-D` indica el PCM y `--dump-hw-params` muestra las capacidades
publicadas al reproducir el WAV de prueba. Espera audio y anota formatos,
tasas y rangos. A continuación el demo del motor solicita 48 kHz estéreo y
128 frames × dos períodos y muestra los valores negociados en `audio-ready`.
Al final imprime métricas y XRUN. Si 128 no sirve en esa salida, prueba otro
tamaño documentado por la consulta, con `--period`. Ajusta `--periods`
cuando el dispositivo requiera más períodos y registra el resultado.

```sh
aplay -D 'PCM_VERIFICADO' --dump-hw-params artifacts/dsp-audition.wav
./realtime/build-stm32/cv-daw-engine --alsa-device 'PCM_VERIFICADO' --demo --seconds 8 --profile
```

Para la primera prueba de aplicación, conserva 48 kHz estéreo. Si el
dispositivo físico no admite ese modo, utiliza otro PCM o un plugin ALSA
validado y mide su latencia. El motor no cambia la tasa interna ni la rejilla
musical en función del dispositivo.

## D. IPC

**Placa**. El script mock inicia el motor offline y escribe comandos por
memoria compartida usando la biblioteca del mismo build. Espera un resumen
con frames y comandos consumidos. La segunda prueba usa el instrumento
completo con cuatro WAV sintéticos y valida golpes y mezcla offline. Requiere
NumPy para el Python elegido. Ambos procesos deben ejecutarse como el mismo
usuario y debe haber un solo productor.

```sh
python3 realtime/tests/test_mock.py realtime/build-stm32/cv-daw-engine realtime/build-stm32/libcv_daw_ipc.so
python3 realtime/tests/test_performance_ipc.py realtime/build-stm32/cv-daw-engine realtime/build-stm32/libcv_daw_ipc.so
```

## E. Cámara y dependencias Python

Conecta la cámara admitida por tu imagen, por ejemplo una webcam UVC en el
puerto USB host, o un sensor CSI admitido siguiendo las instrucciones de
conexión del kit. **Placa**. Lista nodos y luego consulta formatos y controles
del nodo real. `--stream-count=180` captura 180 frames por mmap y descarta
los datos en `/dev/null`. Espera frames y una estimación de FPS que puedas
comparar con la configuración solicitada. Para confirmar un modo anunciado,
usa `--set-fmt-video` y `--set-parm` con los valores de la combinación
seleccionada, y consulta `--get-fmt-video` y `--get-parm` para el readback.

```sh
v4l2-ctl --list-devices
v4l2-ctl -d /dev/videoN --list-formats-ext
v4l2-ctl -d /dev/videoN --list-ctrls-menus
v4l2-ctl -d /dev/videoN --stream-mmap --stream-count=180 --stream-to=/dev/null
```

Usa NumPy, OpenCV y el runtime STAI disponibles para el ABI de Python de OpenSTLinux. Selecciona
paquetes compatibles de la imagen o del feed de la misma release. Si no hay
rueda importable de MediaPipe, queda pendiente construir un runtime compatible
o validar un backend TFLite con el grafo de pose y manos. La matriz de
paquetes depende del inventario. Para bibliotecas ALSA y Rubber Band verifica
también el runtime de la imagen. Los paquetes y ejecutables compilados en
macOS no sirven como dependencias de la placa.

**Placa**, si los paquetes de sistema ya están disponibles. `venv` crea un
entorno de usuario y `--system-site-packages` permite reutilizar los módulos
integrados en la imagen. La segunda orden importa los tres módulos e imprime
versiones. Si falla, anota el error y resuelve esa dependencia antes de probar
cámara e instrumento. La ruta de inferencia TFLite usa su intérprete propio
y permite ejecutar el grafo compatible en CPU omitiendo el delegado.

```sh
python3 -m venv --system-site-packages .venv
.venv/bin/python -c 'import numpy, cv2, mediapipe; print(numpy.__version__, cv2.__version__, mediapipe.__version__)'
```

## F. Percepción sin audio físico

**Placa**. El lanzador usa el Python indicado, abre el nodo por V4L2, ejecuta
pose y manos y renderiza offline durante la prueba. Ajusta dimensiones y
formato con `--width`, `--height`, `--fourcc` y `--camera-fps` si ya
comprobaste los valores. Para GStreamer usa `--gst-pipeline` en lugar de
`--device`, con caps verificados, BGR y `appsink max-buffers=1 drop=true
sync=false`. Con `--exposure` el código inspecciona el menú y lee de
vuelta los controles. El valor depende de la unidad y el rango del sensor.

```sh
CV_DAW_PYTHON="$PWD/.venv/bin/python" sh tools/run-stm32.sh --pose-backend stai-npu --npu-model /ruta/al/modelo.nb --device /dev/videoN --offline-audio --seconds 20 --metrics artifacts/percepcion.json
```

Espera FPS negociados al inicio y un resumen con `camera_fps` aproximado,
`processed_fps`, frames rastreados y tiempos medio y máximo de percepción.
Los tiempos incluyen conversión, inferencia y filtrado. Repite con una
persona de cuerpo completo, movimientos rápidos y oclusión. Comprueba la
lateralidad. Guarda las métricas antes de activar un delegado opcional.

## G. Instrumento completo

**Placa**. El lanzador inicia y supervisa el motor y el controlador. Sustituye
el PCM y nodo por los verificados. Haz golpes con ambas manos y pies y observa
los cuatro contadores `hits`. Verifica presets, controles expresivos,
mutes, loop y tempo. La opción `--stems` acepta cuatro WAV alineados, en orden
batería, bajo, voz y otros. El motor decodifica esos archivos a float32
estéreo y necesita aproximadamente 1,54 MB por segundo de canción entre los
cuatro stems, más buffers. Empieza con clips cortos. Usa `--bpm` con el
tempo de los stems.

```sh
CV_DAW_PYTHON="$PWD/.venv/bin/python" sh tools/run-stm32.sh --pose-backend stai-npu --npu-model /ruta/al/modelo.nb --device /dev/videoN --alsa-device 'PCM_VERIFICADO' --seconds 60 --metrics artifacts/instrumento.json
```

## H. Medición y cierre

Durante la sesión, `top -H` muestra consumo por hilo en otra terminal. Al
terminar se imprimen máximos de callback, excesos sobre el presupuesto de
render, XRUN, pérdida de IPC y falta de frames de stems. El archivo de
métricas incluye tasas de captura e inferencia. Para medir movimiento a
sonido usa un marcador físico y la salida analógica simultáneamente. Sigue el
[protocolo de aceptación](docs/target-validation.md).

Comprueba primero `ulimit -r` y `ulimit -l` en el usuario ejecutor. Muestran
prioridad RT máxima y límite de memoria bloqueable. Consulta CPUs permitidas
en el inventario. Solo si los datos lo justifican, prueba por separado
`--audio-cpu`, `--fifo-priority` y `--mlock` y compara con la corrida
inicial. Solicita aprobación para configuraciones del sistema que alteren
los permisos o el arranque.

Pulsa **Ctrl+C** una vez en la terminal del instrumento para cerrar cámara,
productor y motor. Un tiempo finito permite obtener el resumen JSON antes del
cierre. Para salir de SSH, `exit` cierra esa sesión. Si vas a retirar la
alimentación, usa primero el apagado normal que provea tu imagen con una
cuenta autorizada. Por ejemplo, en una sesión con permisos de apagado y
systemd, `systemctl poweroff` detiene servicios y desmonta discos. La sesión
SSH se cerrará. Espera a que la placa termine de apagarse antes de quitar
alimentación.

## Problemas habituales

| Síntoma | Comprobación |
| --- | --- |
| SSH agota el tiempo | Revisa IP, red común y listener con `ss -lnt`, que muestra puertos TCP en escucha. |
| `Exec format error`, cargador inexistente o error GLIBC/GLIBCXX | Revisa ELF, cargador, release del SDK y bibliotecas de la imagen en B. |
| ALSA no abre o devuelve código 2 | Comprueba PCM y permisos, detén otros usuarios de esa salida y vuelve a iniciar. Usa las métricas del cierre para detectar underrun. |
| `/cv_daw_shm` ocupado | Detén la instancia previa y sus productores. Tras un cierre abrupto verifica con `ls -l /dev/shm/cv_daw_shm` el propietario y confirma que ningún proceso lo usa antes de autorizar limpiar el objeto. |
| Sin imágenes, FPS 0 o formato distinto | Comprueba el nodo con captura V4L2 y la compilación de OpenCV con el inventario. Las tasas negociadas y medidas pueden diferir. |
| Pose sin manos o izquierda/derecha invertidas | Verifica los modelos, encuadre y convenio del backend con un gesto de una sola mano. |
| FIFO o mlock rechazados | Repite sin esas opciones y guarda los límites y el error antes de plantear cambios del sistema. |
