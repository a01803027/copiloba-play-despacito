"""Multi-person camera band on the four existing instrument buses."""
from dataclasses import dataclass, field
from math import dist, isfinite, sin, tau

from ..brain import Event, MOVE_HIT_CUSHION_FRAMES
from ..features import Features, clamp
from .air_instruments import AIR_PRESETS, AirInstrumentMode, AirPose, demo_landmarks
from .instruments import PRESET_DRUMS_STUDIO

ROLES = ('congas', 'guitar', 'piano', 'drums')
ROLE_LABELS = dict(congas='Congas', guitar='Guitarra', piano='Piano', drums='Bateria')
BUSES = dict(guitar=0, piano=1, congas=2, drums=3)
CONGAS = ((61, 60), (62, 61))
HOLD_SECONDS = 0.85


@dataclass
class Player:
    center: tuple
    seen: float
    hands: tuple = (None, None)
    direction: list = field(default_factory=lambda: [0, 0])
    last_hit: list = field(default_factory=lambda: [-1e9, -1e9])
    velocity: tuple = (0.0, 0.0)
    scale: float = 0.0
    pose: AirPose | None = None
    controller: AirInstrumentMode | None = None
    energy: float = 0.0
    stage_x: float = 0.5


class Ensemble:
    def __init__(self, style, bpm, capacity=4, *, assignments=None, settings=None):
        if not 1 <= capacity <= len(ROLES):
            raise ValueError("El ensamble admite de 1 a 4 personas")
        self.style = style
        self.bpm = bpm
        self.players = [None] * capacity
        selected = list(assignments or ROLES[:capacity])
        if len(selected) != capacity or len(set(selected)) != capacity or any(role not in ROLES for role in selected):
            raise ValueError('Asigna un instrumento distinto por puesto: congas,guitar,piano,drums')
        self.roles = selected + [role for role in ROLES if role not in selected]
        self.settings = settings
        self.selected = 0
        self.visible = []
        self.pending = []
        self.releases = []
        self.presets_dirty = True
        self.band_energy = 0.0
        self.shared_chord_name = style.progression[0].name
        self.genre_key = style.key
        self.beat_active = True
        self.tick = 0

    def demo(self, seconds):
        poses = [demo_landmarks(seconds, 1 - (i + 0.5) / len(self.players), i, scale=0.15)
                 for i in range(len(self.players))]
        return self.observe(poses, seconds, 1.0, mirror=True)

    def observe(self, poses, timestamp, aspect, *, mirror=True):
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
                self._release_player(player)
                self.players[slot] = None
        assignments = self._match(detections, timestamp, aspect)
        used = set(assignments.values())
        free = (slot for slot, player in enumerate(self.players) if player is None)
        newcomers = sorted((i for i in range(len(detections)) if i not in used),
                           key=lambda i: detections[i][0][0], reverse=mirror)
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
            role = self.roles[slot]
            if role == 'congas' and 0 < dt <= 0.18:
                self._gestures(slot, player, hands, dt, timestamp)
            elif not 0 < dt <= 0.18:
                player.direction[:] = [0, 0]
            player.pose = AirPose.from_landmarks(pose, timestamp, aspect, mirror=mirror)
            if role != 'congas' and player.controller is None:
                player.controller = AirInstrumentMode(self.style, role, self.settings, bus=BUSES[role])
            if 0 < dt <= 0.25:
                player.velocity = tuple(0.4 * v + 0.6 * (new - old) / dt
                                        for v, new, old in zip(player.velocity, hip, player.center))
                h_spd = 0.0
                for prev_h, cur_h in zip(player.hands, hands):
                    if prev_h is not None and cur_h is not None:
                        h_spd = max(h_spd, dist(prev_h, cur_h) / dt)
                target_e = clamp(h_spd / 5.0 + 0.4 * dist((0.0, 0.0), player.velocity))
                player.energy = 0.72 * player.energy + 0.28 * target_e
            else:
                player.velocity = (0.0, 0.0)
                player.energy *= 0.85
            player.stage_x = 1.0 - hip[0] if mirror else hip[0]
            player.center, player.hands, player.seen, player.scale = hip, hands, timestamp, scale
        for slot, player in enumerate(self.players):
            if player and slot not in assignments:
                player.hands = (None, None)
                player.pose = None
                player.direction[:] = [0, 0]
                player.energy *= 0.80
        # Sync Guitar player's live chord name + compute real ensemble energy & arm heights for Wearable Shirt!
        active_energies = [p.energy for p in self.players if p is not None and p.pose is not None]
        self.band_energy = clamp(max(active_energies, default=0.0) * 0.7 + (sum(active_energies) / max(1, len(active_energies))) * 0.3)
        guitar_ctrl = None
        for slot, player in enumerate(self.players):
            if player and self.roles[slot] == 'guitar' and player.controller is not None:
                guitar_ctrl = player.controller
                self.shared_chord_name = guitar_ctrl.current_chord_name
                break
        if guitar_ctrl is not None:
            for slot, player in enumerate(self.players):
                if player and self.roles[slot] == 'piano' and player.controller is not None:
                    player.controller.chord_degree = guitar_ctrl.chord_degree
                    player.controller.current_chord_name = guitar_ctrl.current_chord_name
        avg_lh = avg_rh = 0.0
        n_vis = 0
        for p in self.players:
            if p and p.pose is not None:
                n_vis += 1
                if p.pose.hands[0] is not None:
                    avg_lh += clamp(0.75 - 0.55 * p.pose.hands[0][1])
                if p.pose.hands[1] is not None:
                    avg_rh += clamp(0.75 - 0.55 * p.pose.hands[1][1])
        self.tick = int(timestamp * (self.bpm / 15.0))
        return Features(
            tracked=bool(self.visible),
            energy=max(0.25, self.band_energy) if self.visible else 0.0,
            left_height=clamp(avg_lh / max(1, n_vis)),
            right_height=clamp(avg_rh / max(1, n_vis)),
        )

    def _match(self, detections, timestamp, aspect):
        """Maximize retained players, then minimize total predicted torso distance."""
        # At most four detections: keep only the cheapest assignment per used subset.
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
                    self._release_player(self.players[index])
                    self.players[index].controller = None
                    self.players[index].pose = None
            self.pending = [hit for hit in self.pending if hit[0] not in (slot, other)]
        return key in (ord('q'), ord('Q'), 27)

    def _release_player(self, player):
        if player.controller is not None:
            self.releases.extend(Event(player.controller.output_bus, 1, note, 0.0, 0)
                                 for note in player.controller.playing_notes)

    def _gestures(self, slot, player, hands, dt, now):
        for side, (previous, hand) in enumerate(zip(player.hands, hands)):
            if previous is None or hand is None:
                player.direction[side] = 0
                continue
            speed = (hand[1] - previous[1]) / dt
            if abs(speed) < 0.55:
                player.direction[side] = 0
            if not 1.25 <= abs(speed) <= 18:
                continue
            direction = 1 if speed > 0 else -1
            if direction == player.direction[side] or now - player.last_hit[side] < 0.12:
                continue
            player.direction[side] = direction
            if direction < 0:
                player.last_hit[side] = now
                strength = clamp(0.42 + abs(speed) / 10, 0.45, 0.92)
                self.pending.append((slot, side, hand, strength))

    def events(self, frame):
        events, self.releases = self.releases, []
        if self.presets_dirty:
            events.extend(Event(bus, 4, AIR_PRESETS.get(role, PRESET_DRUMS_STUDIO), 0.0, 0)
                          for role, bus in BUSES.items())
            self.presets_dirty = False
        for slot, side, hand, strength in self.pending:
            # 3-zone expressive Conga articulation strictly in (60=Slap/High, 61=Open Mid, 62=Tumbao Bass).
            if hand[1] <= 0.22:
                note = 62
            elif strength >= 0.78 or hand[1] > 0.55:
                note = CONGAS[side][1]
            else:
                note = CONGAS[side][0]
            events.append(Event(BUSES['congas'], 0, note, strength, frame + MOVE_HIT_CUSHION_FRAMES))
        self.pending.clear()
        for player in self.players:
            if player and player.controller:
                pose = player.pose
                # Buses already have their fixed presets, even when changing performers.
                player.controller.presets_dirty = False
                events.extend(player.controller.update(Features(tracked=pose is not None), frame,
                                                       player.seen, self.bpm, pose=pose))
        return events

    def controls(self):
        # Spatial stereo stage panning from each musician's horizontal position + live band energy dynamics!
        pans = [-0.28, 0.0, 0.28, 0.0]
        rhythm_active = False
        for slot, player in enumerate(self.players):
            if player is not None and player.pose is not None:
                role = self.roles[slot]
                bus = BUSES[role]
                pans[bus] = clamp((player.stage_x - 0.5) * 1.15, -0.65, 0.65)
                if role in ('drums', 'congas') and player.energy >= 0.12:
                    rhythm_active = True
        e = max(0.30, self.band_energy) if self.visible else 0.0
        cut_lift = 1800.0 * e
        return dict(
            bpm=self.bpm,
            energy=e,
            cutoff=[8800.0 + cut_lift, 9600.0 + cut_lift, 10500.0 + cut_lift, 12500.0],
            gain=[0.82, 0.85, 0.80, 0.88],
            reverb=[0.18 + 0.12 * e, 0.08 + 0.10 * e, 0.05, 0.04],
            bend=[0.0] * 4,
            pan=pans,
            delay_send=0.08 + 0.08 * e,
            resonance=0.80,
            sidechain=0.22 if rhythm_active else 0.0,
        )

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
                cv2.putText(image, f"{slot + 1} {ROLE_LABELS[self.roles[slot]]}", (int(clamp(x) * (width - 100)), max(25, int(y * height) - 12)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (60, 240, 240), 2, cv2.LINE_AA)
        cv2.rectangle(image, (0, height - 32), (width, height), (28, 24, 24), -1)
        status = (f"{len(self.visible)}/{len(self.players)} musicos   "
                  f"[1-{len(self.players)}] puesto {self.selected + 1}   "
                  f"[I] {ROLE_LABELS[self.roles[self.selected]]}   [Q] salir")
        cv2.putText(image, status, (8, height - 10), cv2.FONT_HERSHEY_SIMPLEX,
                    min(0.52, width / 1050), (245, 245, 245), 1, cv2.LINE_AA)
        return image
