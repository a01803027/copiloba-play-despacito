"""Menu state and non-blocking JSON-lines control for the GTK frontend."""
import json
import os
import select
import sys

from ..brain import Event
from ..features import Features
from ..modes.ensemble import BUSES, ROLES, Ensemble

DANCE_STYLES = ('lofi', 'afrobeat', 'disco', 'techno', 'rock')
AIR = dict(guitarra='guitar', bateria='drums', piano='piano')
LIMBS = dict(PIANO='rhodes', MARIMBA='marimba', BATERIA='drums', SYNTHE='synth', ELECTRICA='electric_guitar')
SLOTS = ('brazo_izq', 'brazo_der', 'pierna_izq', 'pierna_der')
PARTY = dict(GUITARRA='guitar', BATERIA='drums', CONGAS='congas', PIANO='piano')


class MenuControl:
    def __init__(self, status_fd):
        self.fd = sys.stdin.fileno()
        os.set_blocking(self.fd, False)
        self.status_fd = status_fd
        if status_fd is not None:
            os.set_blocking(status_fd, False)
        self.buffer = b''
        self.closed = False
        self.paused = True
        self.party = None
        self.muted = set()
        self.last_status = 0.0
        self.selection = None
        self.changed_limbs = None

    def wait(self, timeout):
        select.select([self.fd], [], [], timeout)

    def poll(self):
        try:
            chunk = os.read(self.fd, 8192)
        except BlockingIOError:
            return None
        if not chunk:
            self.closed = True
            return None
        lines = (self.buffer + chunk).split(b'\n')
        self.buffer = lines.pop()
        if len(self.buffer) > 4096:
            raise ValueError('Línea de control demasiado larga')
        for line in reversed(lines):
            try:
                message = json.loads(line)
                return message['tipo'], message['payload']
            except (ValueError, TypeError, KeyError):
                continue
        return None

    def people(self, count, now):
        if now - self.last_status < 0.2:
            return
        self.last_status = now
        line = json.dumps({'people': count}) + '\n'
        if self.status_fd is None:
            print(line, end='', flush=True)
        else:
            try:
                os.write(self.status_fd, line.encode())
            except (BrokenPipeError, BlockingIOError):
                pass

    def apply(self, command, composer, settings):
        if command == self.selection:
            return False
        kind, payload = command
        party = None
        paused = False
        changed_limbs = None
        muted = set()
        if kind == 'detener':
            paused = True
        elif kind == 'modo_baile':
            if payload not in DANCE_STYLES:
                raise ValueError('Estilo de baile desconocido')
            composer.set_play_mode('band')
            composer.set_genre(payload)
            composer.band.next_frame = None
            composer.band.presets_dirty = True
        elif kind == 'modo_instrumento':
            instrument = AIR[payload]
            composer.set_air_instrument(instrument)
        elif kind == 'extremidades':
            keys = [LIMBS[payload[k]] if payload[k] is not None else None for k in SLOTS]
            muted = {i for i, key in enumerate(keys) if key is None}
            paused = len(muted) == 4
            if self.selection and self.selection[0] == kind and not self.paused and not paused:
                changed_limbs = {i for i, slot in enumerate(SLOTS) if self.selection[1][slot] != payload[slot]}
            composer.set_limb_presets([key or 'rhodes' for key in keys], direct=True, changed_limbs=changed_limbs)
        elif kind == 'fiesta':
            selected = [PARTY[value] if value is not None else None
                        for value in (payload.get(str(i)) for i in range(1, 5))]
            available = [role for role in ROLES if role not in selected]
            muted = {BUSES[role] for role in available}
            roles = [role or available.pop(0) for role in selected]
            party = Ensemble(composer.band.profile, composer.bpm, assignments=roles, settings=settings)
            if self.party:
                # Retain player identity across card edits, reset instrument gesture state.
                party.players = self.party.players
                for player in party.players:
                    if player:
                        player.controller = None
                        player.hands = (None, None)
            paused = len(muted) == 4
        else:
            raise ValueError('Comando de interfaz desconocido')
        self.paused, self.party, self.muted = paused, party, muted
        self.changed_limbs = changed_limbs
        self.selection = command
        return True

    def silence(self, bridge, composer, shirt):
        ctrl = composer.controls(Features(tracked=False))
        ctrl.update(gain=[0.0] * 4, stem_volumes=[0.0] * 4, energy=0.0)
        bridge.controls(ctrl)
        for bus in range(4):
            for _ in range(2):
                bridge.send(Event(bus, 2, 0, 0.0, 0))
        if shirt:
            shirt.standby()
