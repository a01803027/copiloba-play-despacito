# Protocolo de aceptación en la placa

Seguir las etapas de [STM32_SETUP.md](../STM32_SETUP.md) antes de ajustar las
prioridades. Capturar el inventario con `tools/board-audit.sh` y anotar revisión
de la aplicación, imagen y SDK, sensor, ALSA, formato, geometría y runtime IA.

- Medir la señal física de movimiento y la salida analógica con un marcador
  sincronizado y cámara de alta velocidad o un sensor de movimiento y
  osciloscopio. Variar la fase respecto a la exposición y a la rejilla musical.
  Registrar incertidumbre, p50/p95/p99, máximo, muestras, duración y prueba
  empleada por extremidad. El IPC y el callback miden tramos internos.
- Acordar la carga sostenida, por ejemplo ocho horas con cámara, pose y manos,
  cuatro stems, ráfagas simultáneas, presets, mute, loop, actividad concurrente
  y calentamiento. Comparar períodos de 128 y alternativas admitidas, y registrar
  XRUN, pérdidas IPC, `stem_starved`, CPU, fallos de página y temperatura.
- Comparar `callback_max_us` y `render_over_budget` con el período de servicio.
  El perfil mide el wrapper DSP y excluye E/S y espera del dispositivo. Cero
  excesos de render por sí solo no demuestra cumplimiento de la fecha límite de ALSA.
- Inyectar oclusión, desconexión, productor ausente, dispositivo no disponible
  y reinicio. Verificar recuperación de la aplicación arrancando una sesión
  nueva tras un error ALSA. Conservar los resultados de todas las corridas.
- Si la política normal no alcanza el objetivo, medir cada ajuste de afinidad,
  FIFO y memoria bloqueada por separado. Revisar throttling, CPUs disponibles,
  tráfico IRQ, latencia de planificación y servicio de audio. Probar cambios de
  configuración del sistema solo previa aprobación.

Los objetivos son menos de 35 ms de movimiento a sonido y cero XRUN durante la
carga acordada. La aceptación física está pendiente.
