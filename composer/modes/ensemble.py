"""Multi-person camera band on the four existing instrument buses."""
from dataclasses import dataclass, field
from math import dist, isfinite, sin, tau

from ..brain import Event, KICK_MIN_GAP_FRAMES, MOVE_HIT_CUSHION_FRAMES
from ..features import Features, clamp
from ..procedural import degree_to_midi
from .instruments import PRESET_STEEL_GUITAR, PRESET_DRUMS_STUDIO, PRESET_GRAND_PIANO, PRESET_ELECTRIC_BASS

ROLES = ('Guitarra', 'Bateria', 'Maracas', 'Bajo', 'Piano', 'Congas', 'Cencerro', 'Cascabeles')
PRESETS = (PRESET_STEEL_GUITAR, PRESET_GRAND_PIANO, PRESET_ELECTRIC_BASS, PRESET_DRUMS_STUDIO)
PERCUSSION = {
    'Bateria': ((36, 42), (38, 48)),
    'Maracas': ((70, 70), (70, 70)),
    'Congas': ((61, 60), (62, 61)),
    'Cencerro': ((56, 56), (56, 56)),
    'Cascabeles': ((83, 83), (83, 83)),
}
HOLD_SECONDS = 0.85


@dataclass
class Player:
    center: tuple
    seen: float
    hands: tuple = (None, None)
    direction: list = field(default_factory=lambda: [0, 0])
    last_hit: list = field(default_factory=lambda: [-1e9, -1e9])
    chord: int = 0
    velocity: tuple = (0.0, 0.0)
    scale: float = 0.0


class Ensemble:
    def __init__(self, style, bpm, capacity=4):
        if not 1 <= capacity <= len(ROLES):
            raise ValueError("El ensamble admite de 1 a 8 personas")
        self.style = style
        self.bpm = bpm
        self.players = [None] * capacity
        self.roles = list(ROLES)
        self.selected = 0
        self.last_kick = -KICK_MIN_GAP_FRAMES
        self.visible = []
        self.pending = []
        self.presets_dirty = True

    def demo(self, seconds):
        """Run the same tracking and instrument paths with a moving virtual band."""
        poses = []
        for i in range(len(self.players)):
            x = 1 - (i + 0.5) / len(self.players)
            beat = seconds * self.bpm / 60
            right_y = 0.45 + 0.09 * sin(tau * beat + i)
            left_y = 0.44 + 0.07 * sin(tau * beat * 0.5 + i)
            pose = [(x, 0.5, 0, 0)] * 33
            for joint, dx, y in ((11, -0.02, 0.32), (12, 0.02, 0.32),
                                 (23, -0.02, 0.55), (24, 0.02, 0.55),
                                 (15, -0.04, left_y), (16, 0.04, right_y)):
                pose[joint] = (x + dx, y, 0, 1)
            poses.append(pose)
        return self.observe(poses, seconds, 1.0)

    def observe(self, poses, timestamp, aspect):
        detections = []
        for pose in poses:
            core = [pose[i] for i in (11, 12, 23, 24)]
            if not all(p[3] >= 0.5 and isfinite(p[0]) and isfinite(p[1]) for p in core):
                continue
            shoulder = tuple(sum(p[i] for p in core[:2]) / 2 for i in (0, 1))
            hip = tuple(sum(p[i] for p in core[2:]) / 2 for i in (0, 1))
            scale = dist((shoulder[0], shoulder[1] * aspect), (hip[0], hip[1] * aspect))
            if scale >= 0.025:
                detections.append((hip, shoulder, scale, pose))

        for slot, player in enumerate(self.players):
            if player and timestamp - player.seen > HOLD_SECONDS:
                self.players[slot] = None
        assignments = self._match(detections, timestamp, aspect)
        used = set(assignments.values())
        free = (slot for slot, player in enumerate(self.players) if player is None)
        newcomers = sorted((i for i in range(len(detections)) if i not in used),
                           key=lambda i: detections[i][0][0], reverse=True)
        for slot, index in zip(free, newcomers):
            self.players[slot] = Player(detections[index][0], timestamp)
            assignments[slot] = index

        self.visible = []
        for slot, index in assignments.items():
            hip, shoulder, scale, pose = detections[index]
            self.visible.append((slot, pose))
            player = self.players[slot]
            dt = timestamp - player.seen
            hands = tuple(((p[0] - shoulder[0]) / scale, (hip[1] - p[1]) * aspect / scale)
                          if p[3] >= 0.55 and isfinite(p[0]) and isfinite(p[1]) else None
                          for p in (pose[15], pose[16]))
            if hands[0] is not None:
                player.chord = min(len(self.style.progression) - 1,
                                   int(clamp(hands[0][1]) * len(self.style.progression)))
            if 0 < dt <= 0.18:
                self._gestures(slot, player, hands, dt, timestamp)
            else:
                player.direction[:] = [0, 0]
            if 0 < dt <= 0.25:
                player.velocity = tuple(0.4 * v + 0.6 * (new - old) / dt
                                        for v, new, old in zip(player.velocity, hip, player.center))
            else:
                player.velocity = (0.0, 0.0)
            player.center, player.hands, player.seen, player.scale = hip, hands, timestamp, scale
        for slot, player in enumerate(self.players):
            if player and slot not in assignments:
                player.hands = (None, None)
                player.direction[:] = [0, 0]
        return Features(tracked=bool(self.visible), energy=0.5 if self.visible else 0.0)

    def _match(self, detections, timestamp, aspect):
        """Maximize retained players, then minimize total predicted torso distance."""
        # At most eight detections: keep only the cheapest assignment per used subset.
        states = {0: (0.0, ())}
        for slot, player in enumerate(self.players):
            if player is None:
                continue
            ahead = min(0.20, max(0, timestamp - player.seen))
            x, y = (p + ahead * v for p, v in zip(player.center, player.velocity))
            options = []
            for idx, (hip, _, scale, _) in enumerate(detections):
                distance = dist((x, y * aspect), (hip[0], hip[1] * aspect))
                if distance <= max(0.09, 0.65 * player.scale) + ahead * 0.30:
                    options.append((idx, distance + 0.24 * abs(scale - player.scale)))
            updated = states.copy()
            for mask, (cost, pairs) in states.items():
                for idx, penalty in options:
                    bit = 1 << idx
                    if mask & bit:
                        continue
                    new_mask = mask | bit
                    total = cost + penalty
                    if new_mask not in updated or total < updated[new_mask][0]:
                        updated[new_mask] = (total, pairs + ((slot, idx),))
            states = updated
        _, pairs = min(states.values(), key=lambda state: (-len(state[1]), state[0]))
        return dict(pairs)

    def handle_key(self, key):
        if ord('1') <= key < ord('1') + len(self.players):
            self.selected = key - ord('1')
        elif key in (ord('i'), ord('I')):
            slot = self.selected
            next_role = ROLES[(ROLES.index(self.roles[slot]) + 1) % len(ROLES)]
            other = self.roles.index(next_role)
            self.roles[slot], self.roles[other] = self.roles[other], self.roles[slot]
            for index in (slot, other):
                if index < len(self.players) and self.players[index]:
                    self.players[index].hands = (None, None)
            self.pending = [hit for hit in self.pending if hit[0] not in (slot, other)]
        return key in (ord('q'), ord('Q'), 27)

    def _gestures(self, slot, player, hands, dt, now):
        role = self.roles[slot]
        for i, (previous, hand) in enumerate(zip(player.hands, hands)):
            if previous is None or hand is None or (role in ('Guitarra', 'Bajo') and i == 0):
                player.direction[i] = 0
                continue
            vx, vy = ((point - old) / dt for point, old in zip(hand, previous))
            speed = vx if role in ('Maracas', 'Cascabeles') and abs(vx) > abs(vy) else vy
            if abs(speed) < 0.55:
                player.direction[i] = 0
            if abs(speed) < (1.6 if role in ('Maracas', 'Cascabeles') else 1.25) or abs(speed) > 18:
                continue
            direction = 1 if speed > 0 else -1
            if direction == player.direction[i] or now - player.last_hit[i] < 0.12:
                continue
            player.direction[i] = direction
            if role in ('Bateria', 'Congas', 'Piano', 'Cencerro') and direction > 0:
                continue
            player.last_hit[i] = now
            strength = clamp(0.42 + abs(speed) / 10, 0.45, 0.92)
            self.pending.append((slot, i, player.chord, hand, direction, strength))

    def events(self, frame):
        events = []
        if self.presets_dirty:
            events.extend(Event(bus, 4, preset, 0.0, 0) for bus, preset in enumerate(PRESETS))
            self.presets_dirty = False
        for slot, side, chord, hand, direction, strength in self.pending:
            hit = frame + MOVE_HIT_CUSHION_FRAMES
            role = self.roles[slot]
            if role in PERCUSSION:
                note = PERCUSSION[role][side][int(hand[1] > 0.55)]
                if note == 36:
                    if hit - self.last_kick < KICK_MIN_GAP_FRAMES:
                        continue
                    self.last_kick = hit
                events.append(Event(3, 0, note, strength, hit))
                continue
            if role == 'Piano':
                key = round(clamp(0.5 + 0.5 * hand[0]) * 14)
                note = degree_to_midi(key, self.style.base_midi, self.style.scale)
                events.extend((Event(1, 0, note, strength, hit), Event(1, 1, note, 0.0, hit + 18000)))
                continue
            bus = 0 if role == 'Guitarra' else 2
            degree = self.style.progression[chord].degree
            offsets = (0, 4, 7, 9) if bus == 0 else (0,)
            if direction > 0:
                offsets = offsets[::-1]
            base = max(40, self.style.base_midi - 12) if bus == 0 else max(28, self.style.base_midi - 24)
            for index, offset in enumerate(offsets):
                note = degree_to_midi(degree + offset, base, self.style.scale)
                on = hit + index * 650
                events.extend((Event(bus, 0, note, strength, on),
                               Event(bus, 1, note, 0.0, on + (17000 if bus == 0 else 11000))))
        self.pending.clear()
        return events

    def controls(self):
        return dict(bpm=self.bpm, energy=0.5, cutoff=[9600, 10500, 3000, 10600],
                    gain=[0.8, 0.85, 0.75, 0.8], reverb=[0.20, 0.05, 0.04, 0.03],
                    bend=[0.0] * 4, pan=[-0.28, 0.0, 0.28, 0.0],
                    delay_send=0.10, resonance=0.8, sidechain=0.0)

    def draw(self, cv2, detector, image, mirror):
        for _, pose in self.visible:
            if all(isfinite(p[0]) and isfinite(p[1]) for p in pose):
                detector.draw(image, pose)
        if mirror:
            image = cv2.flip(image, 1)
        height, width = image.shape[:2]
        for slot, pose in self.visible:
            x, y = pose[0][:2] if pose[0][3] >= 0.5 else pose[11][:2]
            if isfinite(x) and isfinite(y):
                x = 1 - x if mirror else x
                cv2.putText(image, f"{slot + 1} {self.roles[slot]}", (int(clamp(x) * (width - 100)), max(25, int(y * height) - 12)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (60, 240, 240), 2, cv2.LINE_AA)
        cv2.rectangle(image, (0, height - 32), (width, height), (28, 24, 24), -1)
        status = (f"{len(self.visible)}/{len(self.players)} musicos   "
                  f"[1-{len(self.players)}] puesto {self.selected + 1}   "
                  f"[I] {self.roles[self.selected]}   [Q] salir")
        cv2.putText(image, status, (8, height - 10), cv2.FONT_HERSHEY_SIMPLEX,
                    min(0.52, width / 1050), (245, 245, 245), 1, cv2.LINE_AA)
        return image
