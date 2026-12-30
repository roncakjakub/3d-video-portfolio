"""SHRED IT - "What's inside?"   26 s, 780 frames, 30 fps, 9:16 and 16:9 from one scene.

    bash sheet.sh shred_it 10,150,300 [--save]

A two-shaft shredder in a dark workshop eats a gift, a melon and a planet. The core of the planet jams it, bursts into
1,200 marbles, the overfull glass bin gives way, and everything that was ever shredded floods the floor.

How it works
    toys       voxel objects as numpy tables (offset, colour); a toy is HELD as one cluster until a tooth or a crack
               reaches a lump
    release    frame, place and speed of every lump are computed before the simulation, from the tooth envelope
    physics    Bullet: 4,700 boxes + 1,200 spheres, 112 kinematic teeth, live hand-over from cluster to rigid body,
               one glass pane that breaks, one shock that makes the whole floor hop; cached as sim-<hash>.npz
    look       machine, workshop, light, particles; all that moves is played back from Pools or a few keyed objects

Environment variables
    DRY=1      print the numbers (screen boxes, waits of the goal bar, marbles in the picture) and stop
    SIM=0      no physics, for layout stills          RESIM=1  ignore the cache          SAMPLES=n  render samples
"""
import hashlib
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mathutils import noise as mnoise
from study_light_kit import *
from study_light_kit import _mix, _ss
import kit

# ======================================================================================================== SETTINGS
# Everything a client is likely to change. Frames follow the music: 120 bpm, a beat is 15 frames, a bar is 60.
FRAMES = 780
GIFT_POP = 9                                    # the gift bursts
LAND1, RAM1, CRACK1, END1 = 106, 116, 121, 256  # melon: lands, ram hits, breaks open, last lump
RAM_UP, WIDE = 246, 250                         # ram lifts and fetches the planet, hopper flaps swing out
DROP = 292                                      # the ram lets go of the planet
LAND2, RAM2, CRACK2, CRACK3 = 301, 311, 316, 376   # planet: lands, ram hits, first and second crack
REST, CRUMBLE = 407, 457                        # planet: core sits on the shafts, last crust is gone
JAM, TAPS, HOLD = 466, (496, 511, 526), 550     # shafts are stuck, three blows, six silent frames
BURST = 556                                     # the core opens
POUR = 23                                       # length of the marble pour in frames
PANE = 646                                      # the glass front of the bin breaks
SHADOW, SLAM, NEXT = 672, 721, 727              # something bigger: shadow, landing, last word
KNOCKS = (736, 744, 751)                        # something inside the giant gift wants to come out
SPIN_END = 712                                  # shafts come to rest

MARBLES = 1200
CUBE = .75                                      # edge of one voxel
SHAFT_X, SHAFT_R, TIP = 5.3, 4.5, 5.6           # shaft centres, drum radius, tooth tip radius
DISC, DISCS = 1.2, 14                           # disc pitch and number of discs
FLOOR = -22.
BIN_X, BIN_Y, BIN_LOW, BIN_TOP = 10.5, 9., -20.2, -9.6
CORE = 3.0                                      # radius of the glowing core
GIANT = 3.6                                     # voxel edge of the last gift (the first one has .75)
LEAK = 420                                      # marbles that run out of the hole in the giant gift
GRAVITY = -22.                                  # u/s2; the payoff runs with GRAVITY_LATE
GRAVITY_LATE = -36.
SUBSTEPS = int(os.environ.get('SUB', 6))

HAZE = ('#A9BAE0', .0016)                       # colour, density
KEY_WARM, FILL_WARM, RIM_COLD = '#FFB36B', '#FFD3A6', '#5C8DFF'
KEY_POWER, FILL_POWER, RIM_POWER, FAN_POWER = 420000, 26000, 34000, 210000
BIN_POWER = 4200                                # strip lamp above the bin; it must not cast shadows (see lights())
CORE_POWER, FLOOD_POWER = 60000, 95000

# camera keys: frame, target x y z, distance, pitch, yaw (yaw > 0: camera stands on the left)
LENS = {'916': 40, '169': 34}
CAMERA = {
    '916': [
        (-20, .5, 0, 2.0, 47, 20, 28), (30, .5, 0, 2.2, 46, 20, 26), (84, 0, 0, 3.5, 54, 19, 24),
        (LAND1, 0, 0, 3.0, 56, 18, 24), (CRACK1 + 10, 0, 0, 2.4, 49, 19, 23), (RAM_UP - 6, 0, 0, 1.0, 48, 20, 19),
        (WIDE + 16, 0, 0, 3.0, 57, 15, 0), (LAND2 - 6, 0, 0, 4.4, 60, 14, -21), (CRACK2 + 10, 0, 0, 4.6, 54, 15, -25),
        (CRACK3 + 10, 0, 0, 3.0, 50, 17, -21), (REST + 10, 0, 0, 2.6, 48, 17, -11), (JAM, 0, 0, 4.6, 38, 15, 5),
        (HOLD, 0, 0, 5.2, 31, 13, 16), (BURST + 14, 0, 0, 1.5, 55, 11, 17), (BURST + 46, 0, -5, -4.0, 63, 4, 17),
        (PANE - 4, 0, -6, -8.0, 57, 5, 15), (PANE + 34, 0, -8, -6.0, 66, 5, 17), (SLAM - 3, 0, -5, 11.6, 116, 2, 17),
        (FRAMES, 0, -5, 11.6, 107, 2, 4)],
    '169': [
        (-20, 7.5, 0, -.6, 65, 16, 27), (30, 7.5, 0, -.6, 66, 16, 25), (84, 7.5, 0, -1.0, 65, 15, 24),
        (LAND1, 7.5, 0, -1.2, 65, 15, 24), (CRACK1 + 10, 7, 0, -1.6, 63, 15, 23), (RAM_UP - 6, 6.5, 0, -2.0, 63, 16, 19),
        (WIDE + 16, 7, 0, -.4, 64, 13, 0), (LAND2 - 6, 8, 0, 2.2, 70, 12, -21), (CRACK2 + 10, 7.5, 0, 1.8, 68, 13, -25),
        (CRACK3 + 10, 7, 0, .3, 64, 14, -21), (REST + 10, 6, 0, -.4, 60, 14, -11), (JAM, 3.2, 0, 4.6, 39, 13, 5),
        (HOLD, 2.4, 0, 5.4, 31, 12, 16), (BURST + 14, 4, 0, 3.6, 62, 8, 17), (BURST + 46, 4.5, -4, -3.0, 70, 3, 17),
        (PANE - 4, 3, -6, -11.0, 60, 4, 16), (PANE + 34, 3, -8, -9.0, 74, 4, 18), (SLAM - 3, 7, -5, 9.4, 148, 2, 19),
        (FRAMES, 6, -5, 9.6, 130, 2, 4)]}
# short pushes towards the subject: frame, share of the distance, decay in frames
PUNCH = [(GIFT_POP + 1, .07, 5), (LAND1, .06, 5), (RAM1, .045, 4), (CRACK1, .05, 5), (WIDE + 13, .02, 4),
         (LAND2, .08, 6), (RAM2, .05, 4), (CRACK2, .06, 6), (CRACK3, .06, 6), (TAPS[0] + 1, .03, 4),
         (TAPS[1] + 1, .042, 4), (TAPS[2] + 1, .054, 4), (BURST, .14, 6), (PANE, .07, 5), (SLAM, .05, 5),
         (KNOCKS[0], .012, 4), (KNOCKS[1], .018, 4), (KNOCKS[2], .03, 4)]
BLUR = .013                                     # far blur as a share of the picture height

# ============================================================================================================ SETUP
sc = start(FRAMES)
for _name in ('LIGHTS', 'CAMERA'):
    sc.collection.children.link(bpy.data.collections.new(_name))
ENV = os.environ.get
SIMULATE = ENV('SIM') != '0'
F = np.arange(1, FRAMES + 1)                    # frames 1..780
T = np.arange(FRAMES + 1)                       # table index = frame, entry 0 unused
COLUMN = F[:, None]
X90, Y90 = (math.pi / 2, 0, 0), (0, math.pi / 2, 0)


def say(*a):
    print('INFO', *a, flush=True)


def ss(x, a, b):
    """smooth step from 0 at a to 1 at b"""
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def ease(x, a, b):
    return float(ss(x, a, b))


def seeded(n):
    """every section has its own random numbers, so a change in one does not move the others"""
    return np.random.default_rng(n)


def rgb(h):
    return np.array(srgb(h))


# ============================================================================================================= TOYS
def ramp(q, *stops):
    q = min(max(q, 0), .9999) * (len(stops) - 1)
    i = int(q)
    return rgb(stops[i]) * (1 - (q - i)) + rgb(stops[i + 1]) * (q - i)


def fractal(x, y, z, scale):
    return mnoise.fractal(Vector((x, y, z)) * scale, 1.0, 2.0, 4)


def make_gift(r):
    """red box with a golden ribbon, confetti colours inside"""
    rainbow = ['#FF2E4D', '#FF8A1F', '#FFD21F', '#2FD15A', '#1FB6FF', '#3D5BFF', '#B03DFF']
    cells, colours = [], []
    for i, j, k in np.ndindex(7, 7, 7):
        i, j, k = i - 3, j - 3, k - 3
        shell = max(abs(i), abs(j), abs(k)) == 3
        ribbon = shell and (i == 0 or j == 0)
        inside = rainbow[r.integers(7)]
        cells.append((i, j, k))
        colours.append((*rgb('#FFC21F' if ribbon else '#E0102A' if shell else inside), 0))
    for s in (-1, 1):
        for a, b in ((1, 4), (2, 5), (3, 5), (3, 4), (2, 4)):
            cells.append((s * a, 0, b))
            colours.append((*rgb('#FFC21F'), 0))
    cells.append((0, 0, 4))
    colours.append((*rgb('#FFD84A'), 0))
    return np.array(cells) * CUBE, np.array(colours)


def make_melon(r):
    cells, colours = [], []
    for i, j, k in np.ndindex(17, 13, 13):
        i, j, k = i - 8, j - 6, k - 6
        d = math.sqrt((i / 8.3) ** 2 + (j / 6.05) ** 2 + (k / 6.05) ** 2)
        if d > 1:
            continue
        depth = (1 - d) * 6.4
        if depth < 1.0:
            stripe = math.sin(math.atan2(k, j) * 7 + 1.3 * math.sin(i * .9))
            c = rgb('#0C4A1C' if stripe > -.1 else '#3FAE3A')
        elif depth < 1.95:
            c = rgb('#EAF7C4')
        elif (i * 5 + j * 3 + k * 7) % 9 == 0 and depth < 4.6:
            c = rgb('#120A0C')
        else:
            c = ramp((depth - 2) / 4, '#F5203A', '#F5203A', '#FF3D48') * r.uniform(.86, 1.06)
        cells.append((i, j, k))
        colours.append((*c, 0))
    return np.array(cells) * CUBE, np.array(colours)


# four continents (direction x y z, angular size) and three long cloud bands (axis, height, width, gap)
CONTINENTS = (((.30, -.88, .30), .56), ((-.72, -.58, -.36), .40), ((.90, .10, -.36), .36), ((-.62, .52, .50), .46),
              ((.35, .80, -.20), .50), ((.42, -.60, -.70), .25))
CLOUDS = (((.42, .10, .90), .10, .085, 2.2), ((-.38, -.15, .91), .50, .08, 5.6), ((-.30, .20, .93), -.42, .085, 1.0))


def make_planet(r):
    """few large continents, long cloud bands, dark rock, mantle that glows more towards the core (4th value = glow)"""
    lands = [(np.array(c) / np.linalg.norm(c), size) for c, size in CONTINENTS]
    bands = [(np.array(a) / np.linalg.norm(a), h, w, gap) for a, h, w, gap in CLOUDS]
    cells, colours = [], []
    for i, j, k in np.ndindex(21, 21, 21):
        i, j, k = i - 10, j - 10, k - 10
        d = math.sqrt(i * i + j * j + k * k)
        if d < 4.25 or d > 10.2:
            continue
        n = np.array((i, j, k)) / d
        glow = 0
        if d > 9.25:                            # clouds are the only cubes above the ground
            cloud = False
            for axis, height, width, gap in bands:  # an arc of about 200 degrees that gets thin at both ends
                around = math.atan2(n[1] - axis[1] * n[2], n[0] - axis[0] * n[2])
                bend = height + .12 * math.sin(around * 2 + gap)
                thick = max(0, .25 - math.cos(around - gap)) / 1.25
                cloud |= abs(n @ axis - bend) < width * min(1, thick * 2.2)
            if not cloud:
                continue
            c = rgb('#D3E4FF')
        elif d > 8.2:
            h = max(size - math.acos(np.clip(n @ c, -1, 1)) for c, size in lands) + .20 * fractal(*n, 1.5)
            if abs(k) > 7.7:
                c = rgb('#DCEAFF')
            elif h < 0:
                c = ramp((h + .30) / .30, '#0848B8', '#0A62D8', '#1C92F2')
            elif h < .015:
                c = rgb('#D9C46A')
            else:
                c = rgb('#4DB83C') if fractal(n[0] + 9, n[1], n[2], 2.) > .02 else rgb('#23943A')
            c = c * r.uniform(.94, 1.06)
        elif d > 7.25:
            c = rgb('#4A2018') * r.uniform(.7, 1.3)
        else:
            q = (7.25 - d) / 3.0
            c = ramp(q, '#B3160A', '#EE3A0C', '#FF7A12', '#FFC02A') * r.uniform(.88, 1.08)
            glow = .12 + .75 * q ** 1.6
        cells.append((i, j, k))
        colours.append((*c, glow))
    return np.array(cells) * CUBE, np.array(colours)


_r = seeded(11)
TOYS = [make_gift(_r), make_melon(_r), make_planet(_r)]
COUNT = [len(t[0]) for t in TOYS]
OFFSET = np.concatenate([t[0] for t in TOYS])
COLOUR = np.concatenate([t[1] for t in TOYS])
KIND = np.repeat([0, 1, 2], COUNT)
CUBES = len(OFFSET)
PART = [slice(a, a + n) for a, n in zip(np.cumsum([0] + COUNT[:2]), COUNT)]
say('cubes', COUNT, CUBES, 'marbles', MARBLES)


# ======================================================================= HOW THE TOYS ARE HELD: place per frame
def envelope(p):
    """distance of a point to the nearer shaft"""
    return np.minimum(np.hypot(p[..., 0] + SHAFT_X, p[..., 2]), np.hypot(p[..., 0] - SHAFT_X, p[..., 2]))


def landing_height(off, bitten=34):
    """height at which the teeth already hold the lowest `bitten` cubes"""
    z = 20.
    while (envelope(off + (0, 0, z)) < TIP + .36).sum() < bitten:
        z -= .02
    return z


def jolts(r, a, b, amp, step=2):
    """nervous little shocks between frames a and b"""
    k = np.arange(0, FRAMES + 2, step)
    v = r.normal(size=len(k)) * amp
    return np.interp(T, k, v) * ss(T, a, a + 4) * (1 - ss(T, b - 4, b))


def fall(land, z, v, g=22.):
    """height before a landing at speed v on frame `land`"""
    t = np.clip((land - T) / 30, 0, v / g)
    return z + v * t - g / 2 * t * t


def hop(land, length, height):
    q = np.clip((T - land) / length, 0, 1)
    return height * 4 * q * (1 - q)


def squash(hit):
    """the ram arrives at full speed: 3 frames of compression, a short rebound"""
    q = np.clip(T - hit, 0, 999.)
    return .075 * np.where(q < 3, q / 3, np.exp(-(q - 3) / 5) * np.cos((q - 3) * .7)) * (T >= hit)


def ring_down(land, amp, speed):
    q = np.clip(T - land, 0, 999)
    return amp * np.sin(q * speed) * np.exp(-q / 9)


def carried():
    """height of the planet above its landing place: the ram brings it down, waits, lifts a little, lets go"""
    q = np.clip((T - DROP) / (LAND2 - DROP), 0, 1)
    down = 6 + 55 * np.exp(-(T - RAM_UP - 5) / 4.6) + .9 * ss(T, DROP - 9, DROP)
    return np.where(T < DROP, np.minimum(down, 90), 6.9 * (1 - q * q))


Z_LAND = [TIP + 1.74, landing_height(TOYS[1][0]), landing_height(TOYS[2][0])]
Z_CORE = math.sqrt((TIP + CORE - .35) ** 2 - SHAFT_X ** 2)
CENTRE = np.zeros((3, FRAMES + 1, 3))           # toy, frame, xyz
LEAN, ROLL, SQUASH = (np.zeros((3, FRAMES + 1)) for _ in range(3))


def plan_toys(r):
    CENTRE[0, :, 2] = Z_LAND[0] + .12 - .13 * T
    CENTRE[0, :, 0] = jolts(r, 1, 40, .08)
    SQUASH[1], SQUASH[2] = squash(RAM1), squash(RAM2)

    sink = np.clip((T - RAM1) / (END1 - RAM1), 0, 1)
    CENTRE[1, :, 2] = fall(LAND1, Z_LAND[1], 33) + hop(LAND1, 9, .6) - (Z_LAND[1] + 1.9) * sink
    CENTRE[1, :, 2] += jolts(r, RAM1, END1, .09) - SQUASH[1] * 4.5
    CENTRE[1, :, 0] = jolts(r, LAND1, END1, .07)
    LEAN[1] = jolts(r, LAND1, END1, .018)
    ROLL[1] = ring_down(LAND1, .05, .5) + jolts(r, LAND1, END1, .014)

    sink = np.clip((T - RAM2) / (REST - RAM2), 0, 1)
    CENTRE[2, :, 2] = Z_LAND[2] + carried() + hop(LAND2, 9, .5) + (Z_CORE - Z_LAND[2]) * sink
    CENTRE[2, :, 2] += jolts(r, RAM2, REST + 6, .09) - SQUASH[2] * 7.6 * (T < REST)
    CENTRE[2, :, 0] = jolts(r, LAND2, JAM, .06)
    LEAN[2] = jolts(r, LAND2, REST, .012)
    ROLL[2] = ring_down(LAND2, .035, .45) + jolts(r, LAND2, REST, .010)


plan_toys(seeded(12))


def held(toy, f, off):
    """place of the cluster offsets `off` of a toy at frame f (or at an array of frames)"""
    f = np.asarray(f)
    a, b, q = (table[toy, f][..., None] for table in (LEAN, ROLL, SQUASH))
    x, y, z = off[:, 0] * (1 + .45 * q), off[:, 1] * (1 + .45 * q), off[:, 2] * (1 - q)
    y, z = y * np.cos(a) - z * np.sin(a), y * np.sin(a) + z * np.cos(a)
    x, z = x * np.cos(b) + z * np.sin(b), -x * np.sin(b) + z * np.cos(b)
    return np.stack(np.broadcast_arrays(x, y, z), -1) + CENTRE[toy, f][..., None, :]


# ========================================================================= RELEASE: when and how each lump lets go
def crack_seams(cells, r, seeds=6):
    """distance of front cubes to the nearest border between random plates: small = seam that lights up first"""
    p = np.stack([r.uniform(-9, 9, seeds), r.uniform(-9, 9, seeds)], 1)
    d = np.sort(np.linalg.norm(cells[:, None, (0, 2)] - p[None], axis=2), axis=1)
    return d[:, 1] - d[:, 0]


def plan_release(r):
    """REL = frame on which a cube becomes a rigid body, LUMP = its lump, SEAM = frame on which its crack glows"""
    rel, lump, seam = np.full(CUBES, 9999), np.zeros(CUBES, int), np.full(CUBES, 9999.)
    slab = np.zeros(CUBES, bool)
    for toy in range(3):
        s = PART[toy]
        off = OFFSET[s]
        cell = np.round(off / CUBE).astype(int)
        n = len(off)
        ix, iy, iz = cell.T
        hit = envelope(held(toy, F, off)) < TIP + .36
        begin = [4, LAND1, LAND2][toy]
        hit[:begin - 1] = False
        when = np.where(hit.any(0), hit.argmax(0) + 1, 9999.)
        first = when <= begin + 1
        when[first] += r.integers(0, 4, first.sum())
        plates = np.zeros(n, bool)
        if toy == 0:
            when = np.minimum(when, GIFT_POP + r.integers(0, 2, n))
        if toy == 1:
            plates = iy <= -2
            spread = np.hypot(ix / 8, iz / 6) * 2 + r.uniform(0, .8, n)
            when[plates] = np.minimum(when, CRACK1 + spread)[plates]
            late = when > END1 - 14
            when[late] = END1 - r.uniform(0, 14, late.sum())
        if toy == 2:
            near_seam = crack_seams(cell, r)
            for crack, depth in ((CRACK3, -1), (CRACK2, -5)):
                front = iy <= depth
                spread = np.hypot(ix, iz) / 10 * 2.2 + r.uniform(0, .9, n)
                when[front] = np.minimum(when, crack + spread)[front]
                line = front & (near_seam < .5)
                seam[np.arange(CUBES)[s][line]] = crack - 9 + np.hypot(ix, iz)[line] * .6
                plates |= front
            down = np.clip((iz + 6 - .35 * np.hypot(ix, iy)) / 14, 0, 1)
            when = np.minimum(when, REST - 4 + (CRUMBLE - REST) * down + r.uniform(0, 5, n))
        size = np.where(plates[:, None], (3, 2, 3), (2, 2, 1))
        key_ = np.concatenate([np.floor((cell + r.integers(0, 2, 3)) / size), plates[:, None]], 1).astype(int)
        _, inv = np.unique(key_, axis=0, return_inverse=True)
        inv = inv.ravel()
        start_ = np.full(inv.max() + 1, 9999.)
        np.minimum.at(start_, inv, when)
        rel[s] = np.maximum(4, np.floor(start_[inv]))
        lump[s] = inv + lump.max() + 1
        slab[s] = plates
    return rel, lump, seam, slab


REL, LUMP, SEAM, SLAB = plan_release(seeded(13))
PLACE = np.zeros((CUBES, 3))                    # where each cube is on its release frame
for _toy in range(3):
    for _f in np.unique(REL[PART[_toy]]):
        _i = np.nonzero((KIND == _toy) & (REL == _f))[0]
        PLACE[_i] = held(_toy, int(_f), OFFSET[_i])
say('released per 15 frames', np.histogram(REL, np.arange(0, 466, 15))[0].tolist(), 'never', int((REL > FRAMES).sum()))


def shaft_angles():
    """angle of the left shaft in radians (the right one runs the other way) with every hesitation of the story"""
    dip = lambda f, length: np.exp(-((T - f) / length) ** 2)
    w = .34 - .10 * dip(CRACK1 + 8, 14.) + .10 * ss(T, WIDE, WIDE + 20)
    w = w - .16 * dip(CRACK2 + 6, 10.) - .12 * dip(CRACK3 + 6, 10.)
    w = w * (1 - ss(T, JAM - 6, JAM))
    w = w + (T >= BURST) * 1.05 * ss(T, BURST, BURST + 5) * (1 - ss(T, BURST + 40, SPIN_END)) ** 1.3
    angle = np.cumsum(w) * 2 * math.pi / 30
    shocks = [(JAM + 2, 5), (JAM + 11, 4), (JAM + 20, 5), (HOLD - 9, 9)]
    shocks += [(t + 1, 8 + 3 * i) for i, t in enumerate(TAPS)] + [(t + 8, 4 + i) for i, t in enumerate(TAPS)]
    push = np.zeros(FRAMES + 1)
    for f, degrees in shocks:                   # the teeth push forward, the core throws them back
        q = np.clip(T - f, 0, 99)
        push += np.radians(degrees) * np.where(q < 3, q / 3, np.exp(-(q - 3) / 3.5) * np.cos((q - 3) * .9)) * (T >= f)
    push += np.radians(.5) * np.sin(T * 2.4) * ss(T, JAM, JAM + 4) * (1 - ss(T, HOLD - 1, HOLD))
    return angle + push * (T < BURST)


ANGLE = shaft_angles()
OMEGA = np.gradient(ANGLE) * 30


def plan_core(r):
    """the core is part of the planet until REST, then it trembles on the shafts"""
    x = np.where(T < REST, CENTRE[2, :, 0], 0) + jolts(r, JAM, HOLD, .08, 1)
    z = np.where(T < REST, CENTRE[2, :, 2], Z_CORE)
    wobble = jolts(r, REST, JAM, .05, 1) + jolts(r, JAM, HOLD, .10, 1) + 1.1 * np.abs(np.gradient(ANGLE)) * (T > JAM)
    return x, z + wobble * (T >= REST) * (T < BURST)


CORE_X, CORE_Z = plan_core(seeded(14))


def teeth(side, f):
    """(angle, y) of every tooth of one shaft; the discs of the two shafts sit in each other's gaps"""
    for j in range(DISCS):
        if j % 2 == (0 if side < 0 else 1):
            for k in range(8):
                yield -side * (ANGLE[f] + math.radians(45 * k + 13 * j + 26)), (j - (DISCS - 1) / 2) * DISC


def flap_angle(f):
    """hopper flaps: open for the planet, are forced further apart by the giant gift"""
    q, s = max(0, f - WIDE - 14), max(0, f - SLAM)
    a = 30 + 20 * ease(f, WIDE, WIDE + 14) + 1.5 * math.exp(-q / 5) * math.sin(q * 1.1)
    bend = 19 * (1 - math.exp(-s / 1.3)) + 8 * math.exp(-s / 5) * math.sin(s * .9)
    bend += sum(3 * math.exp(-(f - k) / 4) * math.sin((f - k) * 1.1) for k in KNOCKS if f >= k)
    return math.radians(a + bend * (f >= SLAM))


def plan_speed(r):
    """dragged along by a tooth, thrown out as spray, or pushed off as a crust plate when a crack opens"""
    side = np.where(PLACE[:, 0] < 0, -1, 1)
    dx, dz = PLACE[:, 0] - side * SHAFT_X, PLACE[:, 2]
    radius = np.maximum(np.hypot(dx, dz), 1e-3)
    near = radius < TIP + .6
    drag = np.where(near, OMEGA[np.minimum(REL, FRAMES)] * radius * .65, 0)[:, None]
    v = np.stack([-side * dz / radius, np.zeros(CUBES), side * dx / radius], 1) * drag
    v += r.normal(size=(CUBES, 3)) * np.where(near, 1.3, .7)[:, None]
    v[~near] += (0, -3.2, -7.5)
    chance = np.array([0, .13, .09])[KIND]
    chance[(KIND == 1) & (REL > END1 - 14)] = .55   # the last melon lumps are thrown up into the empty hopper
    up = near & (r.random(CUBES) < chance)
    v[up] = np.stack([side[up] * r.uniform(0, 5, up.sum()), r.normal(size=up.sum()) * 3 - 1.5,
                      r.uniform(8, 14, up.sum())], 1)
    plate = SLAB & ~near
    kick = seeded(15).uniform(size=(LUMP.max() + 1, 3))[LUMP]
    out = OFFSET / np.where(KIND == 1, 5., 7.)[:, None]
    melon = KIND == 1
    forward = np.where(melon, 9 + 9 * kick[:, 1], 11 + 7 * kick[:, 1])
    apart, rise = np.where(melon, 10, 13), np.where(melon, 6, 7.5)
    jitter = np.where(melon, 6, 7)
    push = np.stack([out[:, 0] * apart + (kick[:, 0] - .5) * jitter, -forward,
                     out[:, 2] * rise + kick[:, 2] * jitter], 1)
    v[plate] = push[plate] + r.normal(size=(plate.sum(), 3)) * .3
    gift = KIND == 0
    u = OFFSET[gift] / (3.5 * CUBE)
    v[gift] = np.stack([u[:, 0] * 4.5, u[:, 1] * 3.0 - .8, 9.5 + u[:, 2] * 6.5], 1)
    v[gift] += r.normal(size=(gift.sum(), 3)) * (1.6, 1.4, 2.2)
    return v, near, side, plate


SPEED, NEAR, SIDE, PLATE = plan_speed(seeded(16))


def giant_pose(f):
    """falls for 24 frames, bends the flaps, leans towards the viewer and settles askew; returns place and matrix"""
    t = max(0, SLAM - f) / 30
    z = 21.9 + 112 * t - 45 * t * t                # speeds up until it hits
    q = max(0, f - SLAM)
    settle = 1 - math.exp(-q / 3.5) * math.cos(q * .5)
    z += -.9 * settle - .5 * math.exp(-q / 4) * math.sin(q * .9) * (f >= SLAM)
    lean, roll = 6.5 * settle, -4.5 * settle
    for n, k in enumerate(KNOCKS):
        q = max(0, f - k)
        z += (.55 + .3 * n) * 4 * max(0, q / 9 * (1 - q / 9))
        lean -= (1.0 + .8 * n) * math.exp(-q / 5) * math.sin(q * .9)
        roll += (1.6 + 1.1 * n) * (-1) ** n * math.exp(-q / 6) * math.sin(q * .8)
    turn = (Matrix.Rotation(math.radians(lean), 3, 'X') @ Matrix.Rotation(math.radians(roll), 3, 'Y')
            @ Matrix.Rotation(math.radians(-44), 3, 'Z'))
    return (0, -5.4, z), turn


def on_giant(f, cell):
    """world place of a cell of the giant gift"""
    place, turn = giant_pose(f)
    return np.array(turn @ (Vector(cell) * GIANT)) + place


# Cells that break out of the giant gift: frame, cells, start speed. The first one lands in the heap on the last beat.
HOLE = (3, -3, -3)                              # the lowest corner in front
BREAKS = [(KNOCKS[0], [HOLE], (1., -6, -5)), (KNOCKS[1], [(3, -3, -2)], (-5, -8, 7)),
          (KNOCKS[2], [(3, -2, -3), (2, -3, -3), (3, -2, -2), (2, -3, -2), (3, -3, -1), (2, -3, -1), (3, -2, -1)],
           (0, -19, 10))]
CELLS = [(f + 1, c, v) for f, cells, v in BREAKS for c in cells]


def plan_cells(r):
    """release frame, place, rotation and speed of the cells that break out"""
    rel = np.array([f for f, _, _ in CELLS])
    place = np.array([on_giant(f, c) for f, c, _ in CELLS])
    turn = np.array([giant_pose(f)[1].to_quaternion()[:] for f, _, _ in CELLS])
    speed = np.array([v for _, _, v in CELLS], float)
    late = rel > KNOCKS[2]
    middle = place[late].mean(0)
    speed[late] += (place[late] - middle) * 4.6 + r.normal(size=(late.sum(), 3)) * 3
    return rel, place, turn, speed


C_REL, C_PLACE, C_TURN, C_SPEED = plan_cells(seeded(19))


def plan_marbles(r):
    """a ball of marbles behind the flash, then a stream out of the open core, forward instead of up.
    A marble is born only where all others leave it room for the next two frames."""
    place, speed, born = [], [], []
    for f in range(BURST, BURST + POUR + 1):
        n = 14000 if f == BURST else 3600
        if f == BURST:
            p = r.uniform(-5.7, 5.7, (n, 3))
            p = p[np.linalg.norm(p, axis=1) < 5.7] + (0, 0, .8)
        else:
            p = r.uniform((-5.2, -4.0, -.9), (5.2, 2.0, 3.4), (n, 3))
            p = p[(p[:, 0] / 5.2) ** 2 + (p[:, 1] / 4.0) ** 2 < 1]
        p = p + (0, 0, Z_CORE + .4)
        p = p[envelope(p) > TIP + .1]
        p = p[r.permutation(len(p))]
        m = len(p)
        forward = r.uniform(12, 26, m)
        if f == BURST:
            d = (p - (0, 0, Z_CORE)) / 4.6
            forward = 9 + 11 * r.random(m) - d[:, 1] * 7
            v = np.stack([d[:, 0] * 11 + r.normal(size=m) * 1.5, -forward, 2 + d[:, 2] * 9 + r.uniform(0, 3, m)], 1)
        else:
            slow = r.random(m) < .22
            forward[slow] = r.uniform(3, 9, slow.sum())
            rise = r.uniform(1, 4, m)
            v = np.stack([p[:, 0] * 1.5 + r.normal(size=m) * 1.8, -forward, rise], 1)
        if born:
            old_p, old_v, old_f = np.array(place), np.array(speed), np.array(born)
            recent = old_f > f - 14
            t = ((f - old_f[recent]) / 30)[:, None]
            old_p = old_p[recent] + old_v[recent] * t + np.array((0, 0, GRAVITY_LATE / 2)) * t * t
            old_v = old_v[recent] + np.array((0, 0, GRAVITY_LATE)) * t
        else:
            old_p, old_v = np.zeros((0, 3)), np.zeros((0, 3))
        new_p, new_v = [], []
        for a, b in zip(p, v):
            if len(born) + len(new_p) >= MARBLES:
                break
            room = True
            for ps, vs in ((old_p, old_v), (np.array(new_p).reshape(-1, 3), np.array(new_v).reshape(-1, 3))):
                for dt in (0, .034, .07):
                    d = ps + vs * dt - a - b * dt
                    if len(d) and (d * d).sum(1).min() < .84 ** 2:
                        room = False
                        break
                if not room:
                    break
            if room:
                new_p.append(a)
                new_v.append(b)
        place += new_p
        speed += new_v
        born += [f] * len(new_p)
    return np.array(born), np.array(place), np.array(speed)


def plan_leak(r):
    """golden marbles run out of the hole in the giant gift, in a gush after every knock"""
    born, place, speed = [], [], []
    out = np.array((0, -1, -.35))
    for f in range(KNOCKS[0] + 6, FRAMES - 1):
        since = min(f - k for k in KNOCKS if f >= k)
        wanted = 3 + int(9 * math.exp(-max(0, since - 3) / 4)) * (since >= 3) + 14 * (f > KNOCKS[2] + 1)
        new = []
        for _ in range(wanted * 6):
            if len(new) >= wanted or len(born) >= LEAK:
                break
            p = on_giant(f, HOLE) + r.uniform(-1.3, 1.3, 3) + (0, -.6, -.3)
            v = out * r.uniform(7, 15) + r.normal(size=3) * 1.6
            age = [(f - b) / 30 for b in born[-60:]]
            old = [q + w * a + np.array((0, 0, GRAVITY_LATE / 2)) * a * a
                   for q, w, a in zip(place[-60:], speed[-60:], age)]
            if all(((q - p) ** 2).sum() > .86 ** 2 for q in old + [n[0] for n in new]):
                new.append((p, v))
        for p, v in new:
            born.append(f)
            place.append(p)
            speed.append(v)
    return np.array(born), np.array(place), np.array(speed)


BORN, M_PLACE, M_SPEED = plan_marbles(seeded(17))
POURED = int(BORN.max())
BORN, M_PLACE, M_SPEED = (np.concatenate(pair) for pair in zip((BORN, M_PLACE, M_SPEED), plan_leak(seeded(20))))
LEAKING = BORN > POURED
MARBLES = len(BORN)
say('marbles in the first frame', int((BORN == BURST).sum()), 'all', MARBLES, 'last birth of the pour', POURED - BURST,
    'out of the giant', int(LEAKING.sum()))


# ========================================================================================================== PHYSICS
def layers(*on):
    return [i in on for i in range(20)]


def gravity_at(f):
    """tilts forward for a moment when the pane breaks, and lifts once when the giant gift lands"""
    if f < BURST and not WIDE + 13 <= f < WIDE + 15:
        return (0, 0, GRAVITY)
    if PANE <= f < PANE + 9:
        return (0, -44, GRAVITY_LATE * .8)
    if PANE + 9 <= f < PANE + 34:
        return (0, -4, GRAVITY_LATE)
    if SLAM <= f < SLAM + 3:
        return (0, 0, 62)
    if WIDE + 13 <= f < WIDE + 15:              # the flaps bang against their stops and shake everything loose
        return (0, 0, 50)
    for k, tilt in zip(KNOCKS, (-12, 10, -14)):     # the heap hops, then a wave runs forward, back and forward
        if k <= f < k + 2:
            return (0, 0, 60)
        if k + 2 <= f < k + 8:
            return (0, tilt, GRAVITY_LATE)
    return (0, 0, GRAVITY_LATE)


class ShredderWorld:
    """Collision layers: 0 = everything below the shafts and the marbles, 1-4 = cubes between the shafts (each meets a
    quarter of its neighbours, so nothing wedges), 5 = switched-off pane,
    19 = parked bodies and cubes that slip through"""
    PARKED, HOT, OFF = layers(19), layers(0), layers(5)

    def __init__(s):
        m = mat('simulation')
        s.m = m
        cube = mesh('sim_cube', [('box', (.74,) * 3, (0, 0, 0), m)])
        ball = mesh('sim_ball', [('ball2', (.82,) * 3, (0, 0, 0), m)])
        s.b = Bullet(SUBSTEPS, 12, GRAVITY)
        for i in range(CUBES):
            s.b.add(cube, (i % 70 * 2, i // 70 * 2, -300), None, 1, 'BOX', friction=.45, restitution=.12,
                    kinematic=True, collision_collections=s.PARKED, angular_damping=.25, linear_damping=.03)
        for i in range(MARBLES):
            s.b.add(ball, (i % 70 * 2, i // 70 * 2, -340), None, 1, 'SPHERE', friction=.35, restitution=.42,
                    kinematic=True, collision_collections=s.PARKED, angular_damping=.12, linear_damping=.02)
        cell = mesh('sim_cell', [('box', (.95 * GIANT,) * 3, (0, 0, 0), m)])
        for i in range(len(CELLS)):
            s.b.add(cell, (i * 6, 0, -380), C_TURN[i], 45, 'BOX', friction=.4, restitution=.1, kinematic=True,
                    collision_collections=s.PARKED, angular_damping=.1, linear_damping=.0)
        s.build_machine()
        s.b.w.use_split_impulse = True
        s.b.setup(use_start_deactivated=False)
        for body in s.b.extra:
            body[0].rigid_body.collision_collections = layers(*range(19))
        # invisible pane: cubes stay in the hopper, marbles may pour over the front
        s.hopper_front.rigid_body.collision_collections = layers(1, 2, 3, 4)
        r = seeded(21)
        s.layer = r.integers(1, 5, CUBES)
        s.patience = 12 * (r.normal(size=CUBES) + 1)
        s.state, s.age = np.zeros(CUBES, int), np.zeros(CUBES)     # 1 between the shafts, 2 slipping, 3 below
        s.slipped = 0
        s.rolling = np.zeros(MARBLES, bool)
        s.runner = r.random(MARBLES) < .035    # these keep rolling towards the lens until the cut
        s.cubes_at, s.marbles_at = {}, {}
        for i in range(CUBES):
            s.cubes_at.setdefault(int(REL[i]), []).append(i)
        for i in range(MARBLES):
            s.marbles_at.setdefault(int(BORN[i]), []).append(i)

    def wall(s, size, loc, friction=.4, moving=False):
        me = mesh('wall', [('box', size, (0, 0, 0), s.m)])
        return s.b.static(me, loc, (0, 0, 0), 'BOX', friction, .1, moving)

    def build_machine(s):
        middle, height = (BIN_LOW + BIN_TOP) / 2, BIN_TOP - BIN_LOW
        s.wall((300, 300, 2), (0, 0, FLOOR - 1), .5)
        s.wall((2 * BIN_X + 2, 2 * BIN_Y + 2, BIN_LOW - FLOOR), (0, 0, (BIN_LOW + FLOOR) / 2), .5)
        for side in (-1, 1):
            s.wall((1, 2 * BIN_Y + 2, height), (side * (BIN_X + .5), 0, middle))
            s.wall((3, 20, 16), (side * 12.75, 0, -2), .1)
            s.wall((1, 24, 40), (side * 19, 0, 24), .1)
            s.wall((6, 17, 14), (side * 14.5, .2, -15), .4)
        s.wall((2 * BIN_X + 2, 1, height), (0, BIN_Y + .5, middle))
        # slanted lips on every wall of the bin: nothing can come to rest on a glass edge
        steep = math.radians(55)
        lip = lambda size, place, turn: s.b.static(mesh('lip', [('box', size, (0, 0, 0), s.m)]), place, turn, 'BOX', .05, .1)
        for side in (-1, 1):
            place = (side * (BIN_X + .8 * .57 + .3 * .82), 0, BIN_TOP + .8 * .82 - .3 * .57)
            lip((1.6, 2 * BIN_Y + 2, .6), place, (0, -side * steep, 0))
        reach = (BIN_Y + 1.1 * .57 + .3 * .82, BIN_TOP + 1.1 * .82 - .3 * .57)
        lip((2 * BIN_X + 2, 2.2, .6), (0, reach[0], reach[1]), (steep, 0, 0))
        s.front_lip = lip((2 * BIN_X + 2, 2.2, .6), (0, -reach[0], reach[1]), (-steep, 0, 0))
        s.pane = s.wall((2 * BIN_X + 2, 1, height), (0, -BIN_Y - .5, middle))
        s.wall((30, 1.5, 22), (0, 9.9, 4), .1)
        s.hopper_front = s.wall((30, 1.2, 17.2), (0, -9.6, 1.1), .1)
        s.flaps = [s.wall((1.2, 20, 10), (0, 0, -50), .1, True) for _ in (0, 1)]
        drum = mesh('drum', [('cyl32', (2 * SHAFT_R, 2 * SHAFT_R, 17), (0, 0, 0), s.m, X90)])
        tooth = mesh('tooth', [('box', (.95, 1.0, 1.25), (0, 0, 0), s.m)])
        s.drums, s.teeth = [], []
        for side in (-1, 1):
            s.drums.append(s.b.static(drum, (side * SHAFT_X, 0, 0), (0, 0, 0), 'CONVEX_HULL', .8, .05, True))
            s.teeth.append([s.b.static(tooth, (0, 0, -60), (0, 0, 0), 'BOX', .8, .05, True) for _ in teeth(side, 0)])
        core = mesh('core', [('ball3', (2 * CORE - .1,) * 3, (0, 0, 0), s.m)])
        s.core = s.b.static(core, (0, 0, 80), (0, 0, 0), 'SPHERE', .3, .1, True)

    def pose(s, f):
        """moves everything kinematic to its place on frame f"""
        f = min(f, FRAMES)
        a = flap_angle(f)
        for n, side in enumerate((-1, 1)):
            for body, (angle, y) in zip(s.teeth[n], teeth(side, f)):
                body.location = (side * SHAFT_X + 5.0 * math.sin(angle), y, 5.0 * math.cos(angle))
                body.rotation_euler = (0, angle, 0)
            s.drums[n].rotation_euler = (0, -side * ANGLE[f], 0)
            x = 11.3 + .6 * math.cos(a) + 5 * math.sin(a)
            s.flaps[n].location = (side * x, 0, 5.6 + 5 * math.cos(a) - .6 * math.sin(a))
            s.flaps[n].rotation_euler = (0, side * a, 0)
        if f < BURST - 2 and f > DROP - 10:
            s.core.location = (CORE_X[f], 0, CORE_Z[f])

    def release(s, f):
        """teleport three frames early, collisions on one frame early with the start speed, then dynamic"""
        o = s.b.o
        for i in s.cubes_at.get(f + 3, ()):
            o[i].location = PLACE[i] - SPEED[i] / 30
        for i in s.cubes_at.get(f + 1, ()):
            o[i].location = PLACE[i]
            o[i].rigid_body.collision_collections = layers(s.layer[i])
        for i in s.cubes_at.get(f, ()):
            o[i].rigid_body.kinematic = False
            s.state[i] = 1
        for i in s.marbles_at.get(f + 3, ()):
            o[CUBES + i].location = M_PLACE[i]
        for i in s.marbles_at.get(f + 1, ()):
            o[CUBES + i].location = M_PLACE[i] + M_SPEED[i] / 30
            o[CUBES + i].rigid_body.collision_collections = s.HOT
        for i in s.marbles_at.get(f, ()):
            o[CUBES + i].rigid_body.kinematic = False
        for i, first in enumerate(C_REL):       # voxels of the giant: the first two hit the heap, the rest only fly
            body = o[CUBES + MARBLES + i]
            if f == first - 3:
                body.location = C_PLACE[i] - C_SPEED[i] / 30
            if f == first - 1:
                body.location = C_PLACE[i]
                body.rigid_body.collision_collections = s.HOT if i < 2 else layers(18)
            if f == first:
                body.rigid_body.kinematic = False

    def change_layers(s, f, p):
        """below the shafts all cubes meet; a cube that is stuck for too long slips through"""
        o = s.b.o
        for i in np.nonzero((s.state >= 1) & (s.state < 3) & (p[:, 2] < -6.4))[0]:
            o[i].rigid_body.collision_collections = s.HOT
            s.state[i] = 3
        inside = (s.state == 1) & (abs(p[:, 0]) < 15) & (abs(p[:, 1]) < 10)
        s.age[inside] += np.where(p[inside, 2] < 7.5, 1, .3)
        limit = 26 if f > CRUMBLE - 20 else 42 if f > CRACK2 else 55
        for i in np.nonzero(inside & (s.age > limit + s.patience))[0]:
            o[i].rigid_body.collision_collections = s.PARKED
            s.state[i] = 2
            s.slipped += 1

    def slow_marbles(s, f, p):
        """a marble that has landed loses its speed, so most of them stay in the picture"""
        if f < BURST:
            return
        for i in np.nonzero(~s.rolling & (BORN < f) & (p[:, 2] < FLOOR + 1.1))[0]:
            body = s.b.o[CUBES + i].rigid_body
            body.linear_damping, body.angular_damping = (.30, .20) if s.runner[i] else (.86, .7)
            s.rolling[i] = True

    def step(s, f, p, q):
        s.pose(f + 1)
        sc.gravity = gravity_at(f + 1)
        if f == BURST - 3:
            s.core.rigid_body.collision_collections = s.PARKED
        if f == BURST - 2:
            s.core.location = (0, 0, 80)
        if f == PANE - 1:
            s.pane.rigid_body.collision_collections = s.OFF
            s.front_lip.rigid_body.collision_collections = s.OFF
            for body in s.b.o:                  # a sleeping heap would not notice that the glass is gone
                body.rigid_body.use_deactivation = False
        s.release(f)
        s.change_layers(f, p[:CUBES])
        s.slow_marbles(f, p[CUBES:CUBES + MARBLES])

    def run(s):
        s.pose(1)
        p, q = s.b.run(s.step)
        s.b.clear()
        say('slipped through', s.slipped, 'physics', LOG['physics_s'], 's')
        return p.astype('f4'), q.astype('f4')


def bodies():
    """positions and rotations of all bodies on all frames: from the cache, or simulated now"""
    n = CUBES + MARBLES + len(CELLS)
    if not SIMULATE:
        p, q = np.zeros((FRAMES, n, 3), 'f4'), np.zeros((FRAMES, n, 4), 'f4')
        p[:] = (0, 0, -90)
        q[..., 0] = 1
        return p, q
    h = hashlib.md5()
    for table in (PLACE, REL, SPEED, BORN, M_PLACE, M_SPEED, ANGLE, CORE_Z, C_REL, C_PLACE, C_TURN, C_SPEED,
                  [flap_angle(f) for f in range(FRAMES + 1)], [gravity_at(f) for f in range(FRAMES + 1)],
                  [SHAFT_X, SHAFT_R, TIP, BIN_LOW, BIN_TOP, BIN_X, BIN_Y, SUBSTEPS, PANE, 4]):
        h.update(np.round(np.array(table, float), 3).tobytes())
    cache = f'{OUT}/sim-{h.hexdigest()[:10]}.npz'
    if os.path.exists(cache) and not ENV('RESIM'):
        z = np.load(cache)
        LOG['rigid_bodies'], LOG['physics_s'] = n, float(z['s'])
        return z['P'].astype('f4'), z['Q'].astype('f4')
    p, q = ShredderWorld().run()
    np.savez_compressed(cache, P=p, Q=q.astype('f2'), s=LOG['physics_s'])
    return p, q


BODY_P, BODY_Q = bodies()
LIVE = COLUMN > REL[None]
HELD_P, HELD_Q = np.zeros((FRAMES, CUBES, 3), 'f4'), np.zeros((FRAMES, CUBES, 4), 'f4')
for _toy in range(3):
    HELD_P[:, PART[_toy]] = held(_toy, F, OFFSET[PART[_toy]])
    _q = qmul(qaxis((0, 1, 0), ROLL[_toy, 1:]), qaxis((1, 0, 0), LEAN[_toy, 1:]))
    HELD_Q[:, PART[_toy]] = _q[:, None]
CUBE_P = np.where(LIVE[..., None], BODY_P[:, :CUBES], HELD_P)
CUBE_Q = np.where(LIVE[..., None], BODY_Q[:, :CUBES], HELD_Q)
MARBLE_P = np.where((COLUMN >= BORN[None])[..., None], BODY_P[:, CUBES:CUBES + MARBLES], (M_PLACE + M_SPEED / 30)[None].astype('f4'))
MARBLE_Q = BODY_Q[:, CUBES:CUBES + MARBLES]
if SIMULATE:
    _done = LIVE & (CUBE_P[..., 2] < -5.5)
    PASSED = np.where(_done.any(0), _done.argmax(0) + 1, 9999)     # frame on which a cube has gone through the shafts
else:
    PASSED = np.minimum(REL + 25, FRAMES)


# =========================================================================================================== CAMERA
def monotone(xk, yk, x):
    """monotone cubic interpolation: long moves without overshoot"""
    h = np.diff(xk)
    d = np.diff(yk, axis=0) / h[:, None]
    m = np.zeros_like(yk)
    a, b = d[:-1], d[1:]
    w1, w2 = (2 * h[1:] + h[:-1])[:, None], (h[1:] + 2 * h[:-1])[:, None]
    ok = a * b > 0
    m[1:-1][ok] = ((w1 + w2) / (w1 / np.where(ok, a, 1) + w2 / np.where(ok, b, 1)))[ok]
    m[0] = d[0]
    i = np.clip(np.searchsorted(xk, x, 'right') - 1, 0, len(xk) - 2)
    t = ((x - xk[i]) / h[i])[:, None]
    h = h[i][:, None]
    return ((2 * t**3 - 3 * t**2 + 1) * yk[i] + (t**3 - 2 * t**2 + t) * h * m[i]
            + (3 * t**2 - 2 * t**3) * yk[i + 1] + (t**3 - t**2) * h * m[i + 1])


MOTOR_LOAD = (-2.0 + .5 * ss(T, 4, 9) * (1 - ss(T, 40, 90))
              + 2.0 * ss(T, RAM1, CRACK1 + 6) * (1 - ss(T, END1 - 20, END1 + 10))
              + 2.7 * ss(T, RAM2, CRACK2 + 10) + 1.3 * ss(T, JAM, JAM + 8))
MOTOR_LOAD = np.where(T >= BURST, -2. + 4.0 * np.exp(-(T - BURST) / 14.), MOTOR_LOAD)
_r = seeded(18)
MOTOR_LOAD += jolts(_r, 3, 90, .05) + jolts(_r, RAM1, END1, .10) + jolts(_r, RAM2, BURST, .13)


class Rig:
    """camera path from CAMERA and PUNCH; the shake follows the load of the motor"""
    def __init__(s):
        s.path = {k: s.track(k) for k in CAMERA}

    def track(s, fmt):
        keys_ = np.array(CAMERA[fmt], float)
        y = keys_[:, 1:].copy()
        y[:, 3] = np.log(y[:, 3])
        v = monotone(keys_[:, 0], y, F.astype(float))
        v = np.concatenate([np.repeat(v[:1], 4, 0), v, np.repeat(v[-1:], 4, 0)])
        w = np.exp(-.5 * (np.arange(-4, 5) / 2.) ** 2)
        v = sum(w[i] / w.sum() * v[i:i + FRAMES] for i in range(9))
        target, dist, pitch, yaw = v[:, :3].copy(), np.exp(v[:, 3]), np.radians(v[:, 4]), np.radians(v[:, 5])
        shake = np.zeros(FRAMES)
        for f, share, decay in PUNCH:
            q = F - f
            kick = np.where(q >= 0, np.exp(-q / decay), 0)
            dist *= 1 - share * kick * np.minimum(1, (q + 1) / 2)
            shake += kick * share * 4.5
        shake += .035 * np.minimum(1, (MOTOR_LOAD[1:] + 2) / 3)
        noise = seeded(5).normal(size=(FRAMES, 3))
        noise = (noise + np.roll(noise, 1, 0)) / 2
        target += noise * shake[:, None] * (1, .3, 1)
        back = np.stack([-np.sin(yaw) * np.cos(pitch), -np.cos(yaw) * np.cos(pitch), np.sin(pitch)], 1)
        return target + dist[:, None] * back, target, dist

    def project(s, fmt, f, points):
        """picture coordinates (x to the right, y down, 0..1) and depth on frame f"""
        eye, target, _ = (table[f - 1] for table in s.path[fmt])
        look = (target - eye) / np.linalg.norm(target - eye)
        right = np.cross(look, (0, 0, 1))
        right /= np.linalg.norm(right)
        up = np.cross(right, look)
        d = np.asarray(points, float) - eye
        z = np.maximum(d @ look, .01)
        k = LENS[fmt] / 36
        w, h = (9 / 16, 1) if fmt == '916' else (1, 9 / 16)
        return np.stack([.5 + d @ right / z * k / w, .5 - d @ up / z * k / h], -1), d @ look

    def build(s):
        d = bpy.data.cameras.new('camera')
        d.clip_end = 900
        d.sensor_height = d.sensor_width = 36
        s.o = sc.camera = obj('camera', d, col='CAMERA')
        s.focus = obj('camera_focus', None, (0, -3, 2), col='CAMERA')
        for f, p in ((1, (0, -4, 5)), (HOLD, (0, -4, 5)), (BURST, (0, -3, 6)), (BURST + 40, (0, -9, -8)),
                     (PANE, (0, -10, -14)), (SLAM - 8, (0, -14, -14)), (SLAM, (0, -16, 6)), (FRAMES, (0, -16, 6))):
            key(s.focus, 'location', f, p)
        d.dof.use_dof = True
        d.dof.focus_object = s.focus
        return s

    def set(s, fmt):
        d = s.o.data
        s.o.animation_data_clear()
        d.animation_data_clear()
        d.sensor_fit = 'VERTICAL' if fmt == '916' else 'HORIZONTAL'
        d.lens = LENS[fmt]
        eye, target, dist = s.path[fmt]
        before = None
        for i in range(FRAMES):
            turn = (Vector(target[i]) - Vector(eye[i])).to_track_quat('-Z', 'Y')
            e = turn.to_euler('XYZ', before) if before else turn.to_euler()
            before = e
            s.o.location = eye[i]
            s.o.rotation_euler = e
            s.o.keyframe_insert('location', frame=i + 1)
            s.o.keyframe_insert('rotation_euler', frame=i + 1)
            if i % 10 == 0:
                d.dof.aperture_fstop = d.lens / 1000 * d.lens / 36 / (BLUR * dist[i])
                d.dof.keyframe_insert('aperture_fstop', frame=i + 1)


RIG = Rig()


def landing(cell):
    """frame on which a voxel of the giant hits the heap: its fall is stopped"""
    vz = np.diff(BODY_P[:, CUBES + MARBLES + cell, 2]) * 30
    stop = np.nonzero((np.diff(vz) > 8) & (np.arange(FRAMES - 2) > C_REL[cell] + 6))[0]
    return int(stop[0]) + 2 if len(stop) else FRAMES


CELL_LANDS = landing(0) if SIMULATE else 772


# =================================================================================== THE GIANT GIFT, GOAL BAR, NUMBERS
def goal_bar():
    """a cube counts when the teeth tear it off; the core holds the last three per cent"""
    late = (KIND == 0) | ((KIND == 1) & (seeded(22).random(CUBES) < .5))    # keeps running while the melon falls through
    counted = np.where(late, PASSED, REL)
    share = np.array([97 * (counted <= f).sum() / CUBES for f in F])
    for i in range(1, FRAMES):                  # the filling follows softly, so it also runs between two toys
        share[i] = share[i - 1] + (share[i] - share[i - 1]) / (4 if share[i] - share[i - 1] > 3 else 12)
    share[F >= JAM] = 97
    for n, t in enumerate(TAPS):
        share += (F >= t + 1) * (1, 1, .9)[n] * ss(F, t, t + 3)
    share[F >= BURST] = 100
    return np.maximum.accumulate(share)


SHARE = goal_bar()


def numbers():
    """everything that can be checked without a render"""
    still = np.diff(SHARE) < .02
    run, longest = 0, []
    for i, quiet in enumerate(still):
        run = run + 1 if quiet else 0
        if run == 0 or i == len(still) - 1:
            continue
        longest.append((run, i + 2 - run, i + 2))
    longest = [w for w in longest if not any(o[1] == w[1] and o[0] > w[0] for o in longest)]
    say('goal bar stands still (frames, from, to)', sorted(longest, reverse=True)[:5])
    checks = (30, 60, 100, 120, 160, 200, 250, 310, 330, 380, 440, 540)
    say('goal bar', {f: round(float(SHARE[f - 1]), 1) for f in checks})
    if not SIMULATE:
        return
    v = np.linalg.norm(np.diff(CUBE_P, axis=0), axis=2) * 30
    v[~LIVE[1:]] = 0
    vm = np.linalg.norm(np.diff(MARBLE_P, axis=0), axis=2) * 30
    say('speed 50/99/max: cubes', np.percentile(v[v > .1], [50, 99, 100]).round(1).tolist(), 'marbles',
        np.percentile(vm[vm > .1], [50, 99, 100]).round(1).tolist())
    late = PANE - 6
    say('jump at the hand-over', round(float(np.abs(CUBE_P[REL, np.arange(CUBES)] - PLACE).max()), 2),
        'not shredded', int((PASSED > FRAMES).sum()), 'below the floor', int((CUBE_P[-1, :, 2] < FLOOR).sum()),
        int((MARBLE_P[-1, :, 2] < FLOOR).sum()))
    in_bin = lambda p: (abs(p[:, 0]) < BIN_X + .3) & (abs(p[:, 1]) < BIN_Y + .3) & (p[:, 2] < BIN_TOP + 3)
    say('in the bin before the pane breaks', int(in_bin(CUBE_P[late]).sum()), int(in_bin(MARBLE_P[late]).sum()),
        'heap top 90/99 %', np.percentile(CUBE_P[late, in_bin(CUBE_P[late]), 2], [90, 99]).round(1).tolist())
    say('in the bin at the end', int(in_bin(CUBE_P[-1]).sum()), int(in_bin(MARBLE_P[-1]).sum()),
        'front of the flood y 1/10/50 %', np.percentile(CUBE_P[-1, :, 1], [1, 10, 50]).round(1).tolist(),
        'marbles', np.percentile(MARBLE_P[-1, :, 1], [1, 10, 50]).round(1).tolist())
    for crack in (CRACK1, CRACK2, CRACK3):
        q = np.nonzero(PLATE & (REL >= crack) & (REL < crack + 5))[0]
        away = {f: np.linalg.norm(CUBE_P[crack + f - 1, q] - PLACE[q], axis=1) for f in (2, 4, 6, 8)}
        say('crack', crack, 'plates moved, median', {f: round(float(np.median(v)), 1) for f, v in away.items()})
    cells = BODY_P[:, CUBES + MARBLES:]
    say('giant voxel lands on frame', CELL_LANDS, 'place', cells[-1, :2].round(1).tolist())
    landed = (MARBLE_P[..., 2] < FLOOR + 1.2) & (COLUMN > BORN)
    hit = np.where(landed.any(0), landed.argmax(0) + 1, 9999)
    say('marbles on the floor: first', int(hit.min()), 'per 10 frames',
        np.histogram(hit, np.arange(570, 721, 10))[0].tolist())
    say('marble height 50/90 %', {f: np.percentile(MARBLE_P[f - 1, BORN <= f, 2], [50, 90]).round(1).tolist()
                                  for f in range(BURST + 4, PANE, 10)})
    for fmt in CAMERA:
        for f in (BURST + 60, PANE + 20, SLAM - 1, FRAMES):
            shown = []
            for p in (CUBE_P[f - 1], MARBLE_P[f - 1]):
                uv, z = RIG.project(fmt, f, p)
                seen = (uv > 0).all(1) & (uv < 1).all(1) & (z > 1)
                shown.append(int((seen & (p[:, 2] < FLOOR + 3) & (p[:, 1] < -BIN_Y)).sum()))
            say(fmt, 'frame', f, 'on the floor in the picture: cubes, marbles', shown)
        dist = np.linalg.norm(np.concatenate([CUBE_P, MARBLE_P], 1)[500:] - RIG.path[fmt][0][500:, None], axis=2)
        say(fmt, 'nearest body to the lens', round(float(dist.min()), 1), 'on frame', int(dist.min(1).argmin()) + 501)
    moving = np.linalg.norm(np.diff(np.concatenate([CUBE_P, MARBLE_P], 1), axis=0), axis=2)[PANE:]
    say('moving bodies per 10 frames after the pane', [int((m > .06).sum()) for m in moving[::10]])


GIANT_CORNERS = [(x, y, z) for x in (-3.5, 3.5) for y in (-3.5, 3.5) for z in (-3.5, 3.5)]
GIANT_BOW = [(x, 0, z) for x in (-3.5, -1.5, 1.5, 3.5) for z in (4.5, 5.5)]


def giant_box(fmt, f):
    """screen box x0 y0 x1 y1 of the giant gift with its bow"""
    uv, _ = RIG.project(fmt, f, [on_giant(f, c) for c in GIANT_CORNERS + GIANT_BOW])
    return [round(float(v), 3) for v in (*uv.min(0), *uv.max(0))]


def screen_boxes():
    """checks of the framing: giant, glass bin per act, burst of the gift"""
    for fmt in CAMERA:
        for f in (SLAM - 4, SLAM + 6, *(k + 4 for k in KNOCKS), FRAMES):
            uv, _ = RIG.project(fmt, f, [(0, -9, FLOOR), (0, -9, BIN_TOP), (0, -30, FLOOR + 3), on_giant(f, HOLE)])
            say(fmt, f, 'giant box', giant_box(fmt, f), 'y of machine foot, bin top, heap in front, hole',
                uv[:, 1].round(2).tolist())
        x, z = np.meshgrid(np.linspace(-BIN_X, BIN_X, 21), np.linspace(BIN_LOW, BIN_TOP, 21))
        pane = np.stack([x.ravel(), np.full(x.size, -BIN_Y), z.ravel()], 1)
        shown = {}
        for f in (1, 36, 84, 125, 180, 240, 275, 300, 330, 390, REST, 440, JAM, HOLD, BURST + 14, 600, PANE):
            uv, _ = RIG.project(fmt, f, pane)
            shown[f] = int(100 * ((uv > 0) & (uv < 1)).all(1).mean())
        say(fmt, 'glass bin in the picture, %', shown)
        if SIMULATE:
            top = {}
            for f in range(12, 60, 6):
                uv, _ = RIG.project(fmt, f, CUBE_P[f - 1, KIND == 0])
                top[f] = round(float(np.percentile(uv[:, 1], 5)), 2)
            say(fmt, 'y of the highest 5 % of the gift cubes', top)
            out = np.array([RIG.project(fmt, f, MARBLE_P[f - 1, BORN <= f])[0][:, 1].min() for f in range(BURST, 600)])
            say(fmt, 'marbles above the picture for frames', int((out < 0).sum()))


numbers()
screen_boxes()
if ENV('DRY') == '1':
    sys.exit()


# ======================================================================================================== MATERIALS
def nodes(m):
    return m.node_tree, G(m.node_tree), m.node_tree.nodes['Principled BSDF']


def clouds(g, scale, detail=4., rough=.55, stretch=None, co=None):
    """noise in object space"""
    co = co or g('ShaderNodeTexCoord', out='Object')
    if stretch:
        co = g.vm('MULTIPLY', co, stretch)
    return g('ShaderNodeTexNoise', ins={'Vector': co, 'Scale': scale, 'Detail': detail, 'Roughness': rough})


def rgba(h):
    return (*srgb(h), 1)


def darker(g, colour, tint):
    return _mix(g, 1., colour, (*tint, 1), 'MULTIPLY')


def steel(name, base='#97A0A8', smooth_=.20, rough=.55, grime=.6, scale=.45, dirt='#1A1512'):
    """worn metal: roughness clouds, long scratches, oily dirt that is no metal at all"""
    m = mat(name, srgb(base), .4, metal=1)
    t, g, b = nodes(m)
    large, fine = clouds(g, scale, 6.), clouds(g, scale * 5, 5., .65)
    scratch = clouds(g, 1.6, 3., .6, (1., 1., 16.))
    mask = _ss(g, g.m('ADD', g.m('MULTIPLY', large, .55), g.m('MULTIPLY', fine, .5)), .50, .68)
    mask = g.m('MULTIPLY', mask, grime)
    worn = _ss(g, g.m('ADD', g.m('MULTIPLY', large, .7), g.m('MULTIPLY', scratch, .3)), .34, .66, smooth_, rough)
    height = g.m('ADD', fine, g.m('MULTIPLY', scratch, .6))
    bump = g('ShaderNodeBump', ins={'Strength': .10, 'Distance': .05, 'Height': height}, out='Normal')
    t.links.new(_mix(g, mask, rgba(base), rgba(dirt)), b.inputs['Base Color'])
    t.links.new(g.m('ADD', worn, g.m('MULTIPLY', mask, .25)), b.inputs['Roughness'])
    t.links.new(g.m('SUBTRACT', 1., g.m('MULTIPLY', mask, .8)), b.inputs['Metallic'])
    t.links.new(bump, b.inputs['Normal'])
    return m


def paint(name, colour, chips=.62, rough=.42, second=None, stripe=.42):
    """industrial enamel, chipped down to steel; `second` adds diagonal hazard stripes"""
    m = mat(name, srgb(colour), rough)
    t, g, b = nodes(m)
    large, fine = clouds(g, .5, 6.), clouds(g, 2.6, 6., .7)
    chip = _ss(g, g.m('ADD', g.m('MULTIPLY', large, .4), g.m('MULTIPLY', fine, .6)), chips - .02, chips + .02)
    c = rgba(colour)
    if second:
        q = g('ShaderNodeSeparateXYZ', g('ShaderNodeTexCoord', out='Object'), out=None)
        u = g.m('ADD', g.m('ADD', q.outputs[0], q.outputs[1]), q.outputs[2])
        u = g.m('ABSOLUTE', g.m('SUBTRACT', g.m('FRACT', g.m('MULTIPLY', u, stripe)), .5))
        c = _mix(g, _ss(g, u, .235, .265), c, rgba(second))
    c = _mix(g, _ss(g, large, .35, .75, .0, .6), c, darker(g, c, (.25, .22, .20)))
    t.links.new(_mix(g, chip, c, rgba('#8C949B')), b.inputs['Base Color'])
    t.links.new(chip, b.inputs['Metallic'])
    t.links.new(_ss(g, fine, .3, .7, rough - .14, rough + .16), b.inputs['Roughness'])
    return m


def lamp_glass(name, colour, strength):
    # never 0: the toolkit would leave out the colour, and a lamp that is keyed later would shine white
    return mat(name, (0, 0, 0), .5, glow=max(strength, 1e-4), glow_color=srgb(colour))


def key_glow(m, keys_):
    socket = m.node_tree.nodes['Principled BSDF'].inputs['Emission Strength']
    for f, v in keys_:
        socket.default_value = float(v)
        socket.keyframe_insert('default_value', frame=int(f))


def key_value(node, keys_):
    for f, v in keys_:
        node.outputs[0].default_value = float(v)
        node.outputs[0].keyframe_insert('default_value', frame=int(f))


def concrete(name, light, dark, oil=0., scale=.08):
    m = mat(name, srgb(light), .8)
    t, g, b = nodes(m)
    co = g('ShaderNodeNewGeometry', out='Position')
    large, fine = clouds(g, scale, 7., .6, co=co), clouds(g, scale * 7, 5., .65, co=co)
    both = g.m('ADD', g.m('MULTIPLY', large, .65), g.m('MULTIPLY', fine, .35))
    c = _mix(g, _ss(g, both, .36, .64), rgba(dark), rgba(light))
    rough = _ss(g, fine, .3, .7, .62, .9)
    if oil:
        spots = clouds(g, scale * .9, 3., .5, co=g.vm('ADD', co, (31., 7., 0.)))
        spots = _ss(g, spots, .50, .60)
        c = _mix(g, g.m('MULTIPLY', spots, .6), c, darker(g, c, (.22, .22, .25)))
        rough = g('ShaderNodeMix', ins={0: g.m('MULTIPLY', spots, oil), 2: rough, 3: .10}, out=0)
    bump = g('ShaderNodeBump', ins={'Strength': .25, 'Distance': .15, 'Height': fine}, out='Normal')
    t.links.new(c, b.inputs['Base Color'])
    t.links.new(rough, b.inputs['Roughness'])
    t.links.new(bump, b.inputs['Normal'])
    return m


def thin_glass(name, tint='#BFE3FF', body=.0, glints=False):
    """no refraction: transparent, a fresnel reflection and a little dirt. `glints`: a broken piece flashes while it
    turns, whenever it would mirror one of two imaginary lamps"""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    m.surface_render_method = 'BLENDED'
    t = m.node_tree
    t.nodes.clear()
    g = G(t)
    fresnel = g.m('MULTIPLY', g('ShaderNodeFresnel', ins={'IOR': 1.45}), .40 + body)
    dirt = _ss(g, clouds(g, .5, 5.), .5, .8, body, body + .03)
    clear = g('ShaderNodeBsdfTransparent', (*(rgb(tint) * .12 + .88), 1))
    shine = g('ShaderNodeBsdfGlossy', ins={'Color': (1, 1, 1, 1), 'Roughness': .08})
    amount = g.m('ADD', fresnel, dirt)
    if glints:
        geo = g('ShaderNodeNewGeometry', out=None)
        # the normal is bent a little across the piece, so a glint crosses it as a narrow band
        bent = g('ShaderNodeVectorMath', g('ShaderNodeTexCoord', out='Object'), operation='SCALE', ins={'Scale': .30})
        bent = g('ShaderNodeVectorTransform', bent, vector_type='VECTOR', convert_from='OBJECT', convert_to='WORLD')
        bent = g.vm('NORMALIZE', g.vm('ADD', geo.outputs['Normal'], bent))
        view = g('ShaderNodeVectorMath', geo.outputs['Incoming'], operation='SCALE', ins={'Scale': -1.})
        mirror = g.vm('REFLECT', view, bent)
        flash_ = 0.
        for lamp in ((-.55, -.35, .76), (.70, -.45, .55)):
            near = g.vm('DOT_PRODUCT', mirror, tuple(Vector(lamp).normalized()), out='Value')
            flash_ = g.m('MAXIMUM', flash_, _ss(g, near, .955, .992))
        shine = g('ShaderNodeAddShader', shine, g('ShaderNodeEmission', rgba('#FFF1DC'), g.m('MULTIPLY', flash_, 1.6)))
        amount = g.m('MAXIMUM', amount, g.m('MULTIPLY', flash_, .7))
    g('ShaderNodeOutputMaterial', g('ShaderNodeMixShader', amount, clear, shine))
    return m


STEEL = steel('steel')
DARK = steel('steel_dark', '#59616A', .30, .62, .75)
EDGE = steel('steel_worn_edge', '#C9D0D6', .16, .34, .12)
RUST = steel('steel_rusty', '#6B4A38', .45, .8, .7)
GRAPHITE = paint('paint_graphite', '#2B333D', .64)
HAZARD = paint('paint_hazard', '#D9A21B', .63, .45, '#15161A')
RED = paint('paint_red', '#8E1B16', .62)
BLUE = paint('paint_blue', '#1D3A5C', .6)
BULB = lamp_glass('glow_tungsten_bulb', '#FFB062', 6.)
STRIP = lamp_glass('glow_strip_light', '#FFE2B8', 3.)
CAGE_BULB = lamp_glass('glow_cage_bulb', '#FF9A3C', 2.2)
BEACON = lamp_glass('glow_beacon', '#FF7A10', .25)


# =========================================================================================================== MESHES
def solid(name, parts, bevel=.07, segments=2, edge=EDGE):
    """parts: (kind, size or outline, place, material[, rotation[, thickness]])
    kinds: box, cylN and coneK along z, prism = outline in x and z with a thickness along y.
    Every sharp edge gets a bevel in its own bright material: worn edges are what makes metal look real"""
    me = bpy.data.meshes.new(name)
    whole = bmesh.new()
    slots = [edge]
    me.materials.append(edge)
    for part in parts:
        kind, d, loc, m = part[:4]
        turn = Euler(part[4]).to_matrix() if len(part) > 4 and part[4] else None
        if m not in slots:
            slots.append(m)
            me.materials.append(m)
        b = bmesh.new()
        if kind == 'prism':
            h = part[5] / 2
            front = [b.verts.new((x, -h, z)) for x, z in d]
            back = [b.verts.new((x, h, z)) for x, z in d]
            b.faces.new(front)
            b.faces.new(back[::-1])
            for i in range(len(d)):
                n = (i + 1) % len(d)
                b.faces.new((front[i], back[i], back[n], front[n]))
            bmesh.ops.recalc_face_normals(b, faces=b.faces[:])
        else:
            if kind == 'box':
                bmesh.ops.create_cube(b, size=1)
            else:
                cone = kind.startswith('cone')
                bmesh.ops.create_cone(b, cap_ends=True, segments=24 if cone else int(kind[3:] or 24), radius1=.5,
                                      radius2=.5 * float(kind[4:]) if cone else .5, depth=1)
            for v in b.verts:
                v.co = Vector([v.co[i] * d[i] for i in range(3)])
        for f in b.faces:
            f.material_index = slots.index(m)
        if bevel:
            sharp = [e for e in b.edges if len(e.link_faces) == 2 and e.calc_face_angle(0) > .9]
            width = min(bevel, .3 * min(d)) if kind == 'box' else bevel
            bmesh.ops.bevel(b, geom=sharp, offset=width, segments=segments, affect='EDGES', profile=.5, material=0)
        limit = .30 if kind == 'prism' else .62
        for f in b.faces:
            f.smooth = True
        for e in b.edges:
            e.smooth = len(e.link_faces) == 2 and e.calc_face_angle(0) < limit
        for v in b.verts:
            v.co = (turn @ v.co if turn else v.co) + Vector(loc)
        temp = bpy.data.meshes.new('temp')
        b.to_mesh(temp)
        b.free()
        whole.from_mesh(temp)
        bpy.data.meshes.remove(temp)
    whole.to_mesh(me)
    whole.free()
    return me


def key_all(o, path, table, frames=F):
    """one linear key per frame"""
    for f in frames:
        key(o, path, int(f), table(int(f)))
    linear(o)


def key_visible(o, *keys_):
    for f, visible in keys_:
        key(o, 'hide_render', f, not visible)


# ====================================================================================================== THE MACHINE
def shaft_mesh(side):
    """hooked discs and spacers; the hooks lean in the running direction"""
    parts = [('cyl40', (8.2, 8.2, 17), (0, 0, 0), DARK, X90)]
    hook = ((3, SHAFT_R), (12, 4.72), (20, 5.12), (26, 5.56), (31, TIP + .06), (33, 5.45), (32, 4.95), (34, SHAFT_R),
            (40, SHAFT_R))
    for j in range(DISCS):
        y = (j - (DISCS - 1) / 2) * DISC
        if j % 2 != (0 if side < 0 else 1):
            parts.append(('cyl48', (2 * SHAFT_R - .5, 2 * SHAFT_R - .5, .8), (0, y, 0), DARK, X90))
            continue
        outline = []
        for k in range(8):
            for degrees, radius in hook:
                a = -side * math.radians(45 * k + 13 * j + degrees)
                outline.append((radius * math.sin(a), radius * math.cos(a)))
        parts.append(('prism', outline, (0, y, 0), STEEL, None, 1.02))
    y = -8.55
    parts += [('cyl40', (6.6, 6.6, .5), (0, y, 0), GRAPHITE, X90),
              ('cyl40', (4.6, 4.6, .3), (0, y - .3, 0), STEEL, X90),
              ('cyl24', (2.0, 2.0, 2.4), (0, y - 1.2, 0), STEEL, X90),
              ('box', (.5, .12, 1.5), (0, y - .28, 2.55), HAZARD)]
    for a in np.arange(8) * math.pi / 4:
        parts.append(('cyl6', (.42, .42, .3), (2.75 * math.cos(a), y - .32, 2.75 * math.sin(a)), EDGE, X90))
    return solid('shaft_left' if side < 0 else 'shaft_right', parts, .055)


def build_housing():
    m = []
    for s in (-1, 1):
        x = s * 13.9
        m += [('box', (5.2, 17.5, 28.5), (x, .2, -7.7), GRAPHITE), ('box', (5.6, 18, 1.3), (x, .2, 6.3), HAZARD),
              ('box', (5.5, 18, 1.0), (x, .2, -21.4), DARK), ('box', (3.9, .4, 7.2), (x, -8.7, -15.6), DARK),
              ('box', (3.9, .4, 5.0), (x, -8.7, -7.8), DARK), ('box', (7.4, 1.0, 2.0), (s * 8.9, -10.1, 0), GRAPHITE),
              ('cyl32', (4.0, 4.0, 1.3), (s * SHAFT_X, -10.1, 0), STEEL, X90),
              ('cyl24', (2.2, 2.2, .5), (s * SHAFT_X, -10.9, 0), DARK, X90),
              ('box', (1.1, 1.1, 26), (s * 16.9, -7, -8.8), DARK),
              ('cyl16', (.7, .7, 24), (s * 17.0, -4.8, -9.5), RUST)]
        for a in np.arange(6) * math.pi / 3 + .5:
            place = (s * SHAFT_X + 1.55 * math.cos(a), -10.85, 1.55 * math.sin(a))
            m.append(('cyl6', (.42, .42, .3), place, EDGE, X90))
        for q in (-1, 1):
            for z in (5, 1.5, -2, -4.4, -11.4, -20):
                m.append(('cyl6', (.5, .5, .35), (x + q * 2.2, -8.75, z), EDGE, X90))
        for i in range(5):
            m.append(('box', (3.1, .25, .28), (x, -9.0, -6.2 - i * .75), GRAPHITE))
    m += [('box', (30, 1.2, 20), (0, 9.9, 2.4), DARK), ('box', (31, 1.8, 1.4), (0, 9.8, 12.6), HAZARD),
          ('box', (23.4, 1.1, 1.3), (0, -9.75, -7.7), HAZARD)]
    for x in np.arange(-10, 11, 4):
        m.append(('box', (.6, .7, 18), (x, 9.1, 3), STEEL))
        m += [('cyl6', (.5, .5, .4), (x + .9, 9.2, z), EDGE, X90) for z in (7.5, 10.5)]
    obj('machine_housing', solid('machine_housing', m, .09))
    obj('machine_strip_light', mesh('machine_strip_light', [('box', (20.5, .3, .22), (0, -9.4, -8.5), STRIP)]))


def build_flaps():
    parts = [('box', (.8, 18.6, 10), (0, 0, 5), GRAPHITE), ('box', (1.1, 18.9, .9), (0, 0, 10), HAZARD)]
    parts += [('box', (.5, .6, 9), (.6, y, 5), DARK) for y in (-8, -4, 0, 4, 8)]
    parts += [('box', (.5, 18, .6), (.6, 0, z), DARK) for z in (3, 7)]
    frames = [f for f in F if f in (1, FRAMES) or WIDE - 2 < f < WIDE + 40 or SLAM - 2 < f < SLAM + 30]
    for s in (-1, 1):
        name = 'hopper_flap_left' if s < 0 else 'hopper_flap_right'
        me = solid(name, [(kind, size, (s * x, y, z), m) for kind, size, (x, y, z), m in parts], .08)
        o = obj(name, me, (s * 11.5, 0, 5.6), col='PLAYBACK')
        key_all(o, 'rotation_euler', lambda f, s=s: (0, s * flap_angle(f), 0), frames)


def build_bin():
    """steel frame on a plinth, glass on four sides; the front pane is its own object because it breaks"""
    glass = thin_glass('bin_glass')
    middle, height = (BIN_LOW + BIN_TOP) / 2, BIN_TOP - BIN_LOW
    panes = [('box', (.12, 2 * BIN_Y, height), (s * (BIN_X + .2), 0, middle), glass) for s in (-1, 1)]
    panes.append(('box', (2 * BIN_X, .12, height), (0, BIN_Y + .2, middle), glass))
    obj('bin_glass', mesh('bin_glass', panes)).visible_shadow = False
    front = mesh('bin_glass_front', [('box', (2 * BIN_X, .12, height), (0, 0, 0), glass)])
    front = obj('bin_glass_front', front, (0, -BIN_Y - .2, middle))
    front.visible_shadow = False
    key_visible(front, (1, True), (PANE - 1, True), (PANE, False))
    x, y = BIN_X + .3, BIN_Y + .3
    frame = [('box', (.6, .6, height + .9), (a * x, b * y, middle), STEEL) for a in (-1, 1) for b in (-1, 1)]
    for z in (BIN_LOW - .1, BIN_TOP + .3):
        frame += [('box', (2 * x, .6, .6), (0, b * y, z), STEEL) for b in (-1, 1)]
        frame += [('box', (.6, 2 * y, .6), (a * x, 0, z), STEEL) for a in (-1, 1)]
    plinth = BIN_LOW - FLOOR - .4
    frame += [('box', (2 * x + .4, 2 * y + .4, plinth), (0, 0, FLOOR + plinth / 2), GRAPHITE),
              ('box', (2 * x, 2 * y, .4), (0, 0, BIN_LOW - .2), DARK)]
    obj('bin_frame', solid('bin_frame', frame, .08))


def ram_height(f):
    """follows the top of the toy it presses; strikes at 28 u/s, shoots up when the core opens"""
    def top(toy, f):
        return CENTRE[toy, f, 2] + OFFSET[PART[toy], 2].max() * (1 - SQUASH[toy, f]) + .55
    if f < RAM1:
        return min(top(1, RAM1) + 28 * (RAM1 - f) / 30, 48)
    if f <= RAM_UP:
        return top(1, f)
    if f < DROP:                                # shoots up, comes back with the planet hanging below it
        return min(top(1, RAM_UP) + 1.1 * (f - RAM_UP) ** 2, top(2, f)) if f < RAM_UP + 9 else top(2, f)
    if f < RAM2:
        return min(top(2, DROP), top(2, RAM2) + 28 * (RAM2 - f) / 30)
    if f <= REST:
        return top(2, f)
    on_core = Z_CORE + CORE + .6
    if f < BURST:
        return max(top(2, REST) + (on_core - top(2, REST)) * ease(f, REST + 8, CRUMBLE + 6), CORE_Z[f] + CORE + .6)
    return min(on_core + 70 * (f - BURST) / 30, 60)


def build_ram():
    parts = [('cyl48', (8.4, 8.4, 1.0), (0, 0, .5), STEEL), ('cyl48', (8.0, 8.0, .7), (0, 0, 1.3), HAZARD),
             ('cyl32', (4.6, 4.6, 1.4), (0, 0, 2.2), DARK), ('cyl32', (2.3, 2.3, 60), (0, 0, 32), EDGE)]
    for a in np.arange(8) * math.pi / 4:
        parts.append(('cyl6', (.55, .55, .5), (3.2 * math.cos(a), 3.2 * math.sin(a), 1.8), EDGE))
    ram = obj('ram', solid('ram', parts, .08), col='PLAYBACK')
    key_all(ram, 'location', lambda f: (0, 0, float(ram_height(f))))


def build_gauge_and_beacon():
    place = (12.6, -7.0, 7.0)
    obj('beacon_foot', solid('beacon_foot', [('cyl24', (2.1, 2.1, .6), (0, 0, 0), DARK)], .05), place)
    dome = [('cyl24', (1.6, 1.6, 1.5), (0, 0, 1.0), BEACON), ('ball3', (1.6, 1.6, 1.1), (0, 0, 1.75), BEACON)]
    obj('beacon_dome', mesh('beacon_dome', dome), place)
    face, red = lamp_glass('gauge_face', '#FFE9C8', .55), lamp_glass('gauge_red', '#FF2A1A', 1.1)
    place = (13.9, -9.05, -2.4)
    obj('gauge_ring', solid('gauge_ring', [('cyl40', (4.3, 4.3, .7), (0, .1, 0), EDGE, X90)], .12), place)
    marks = [('cyl40', (3.6, 3.6, .1), (0, -.28, 0), face, X90)]
    for i, a in enumerate(np.linspace(-2.2, 2.2, 9)):
        size = (.16 if i % 2 else .26, .05, .5)
        marks.append(('box', size, (1.45 * math.sin(a), -.35, 1.45 * math.cos(a)), red if i > 6 else DARK, (0, a, 0)))
    obj('gauge_face', mesh('gauge_face', marks), place)
    hand = [('box', (.22, .08, 1.7), (0, 0, .6), red), ('cyl16', (.6, .6, .14), (0, 0, 0), DARK, X90)]
    hand = obj('gauge_hand', mesh('gauge_hand', hand), (place[0], place[1] - .45, place[2]), col='PLAYBACK')
    key_all(hand, 'rotation_euler', lambda f: (0, float(np.clip(MOTOR_LOAD[f], -2.2, 2.5)), 0))


CAGES = [(s * 13.9, -9.6, 3.1) for s in (-1, 1)]


def build_cage_lamps():
    obj('cage_bulbs', mesh('cage_bulbs', [('ball3', (.8, .8, 1.2), p, CAGE_BULB) for p in CAGES]))
    parts = []
    for x, y, z in CAGES:
        parts.append(('cyl16', (1.9, 1.9, .5), (x, y + .2, z + 1.0), DARK))
        parts += [('cyl16', (1.9, 1.9, .16), (x, y, z + d), DARK) for d in (-.2, -1.0)]
        for a in np.arange(6) * math.pi / 3:
            parts.append(('box', (.12, .12, 2.1), (x + .85 * math.cos(a), y + .85 * math.sin(a), z), DARK))
    obj('cage_wires', solid('cage_wires', parts, .02, 1))


def build_machine():
    for s in (-1, 1):
        o = obj('shaft_left' if s < 0 else 'shaft_right', shaft_mesh(s), (s * SHAFT_X, 0, 0), col='PLAYBACK')
        key_all(o, 'rotation_euler', lambda f, s=s: (0, -s * ANGLE[f], 0))
    build_housing()
    build_flaps()
    build_bin()
    build_ram()
    build_gauge_and_beacon()
    build_cage_lamps()


# ============================================================================================ VOXELS, CORE, MARBLES
def play(name, me, p, q, size, colour, extra=None):
    """Pool without hidden points: a resting size of .0006 keeps every point alive, so indices and motion blur stay
    right. `extra` adds one float per piece that a material can read as an instancer attribute"""
    pool = Pool(name, me, p.shape[1])
    pool.P[..., :3] = p
    pool.P[..., 3] = np.maximum(size, .0006)
    pool.Q[:] = q
    pool.col[:, :colour.shape[1]] = colour
    o = pool.build()
    for key_, values in (extra or {}).items():
        o.data.attributes.new(key_, 'FLOAT', 'POINT').data.foreach_set('value', np.asarray(values, 'f4'))
    return o


def instance_value(g, name, out='Fac'):
    return g('ShaderNodeAttribute', attribute_type='INSTANCER', attribute_name=name, out=out)


def voxel_material(name='voxel'):
    """toy plastic; mantle cubes glow and cool down after they fell, seams light up shortly before a crack"""
    m = toy(name, rough=.30, edge=.20, grad=0)
    t, g, b = nodes(m)
    clock = g('ShaderNodeValue')
    clock.node.name = clock.node.label = 'film frame'
    key_value(clock.node, ((1, 1), (FRAMES, FRAMES)))
    linear(t)
    colour = instance_value(g, 'col', None)
    cool = _ss(g, g.m('SUBTRACT', clock, instance_value(g, 'released')), 15., 110., 1., .22)
    since = g.m('SUBTRACT', clock, instance_value(g, 'seam'))
    line = g.m('MULTIPLY', _ss(g, since, 0., 3.), _ss(g, since, 12., 45., 1., 0.))
    t.links.new(_mix(g, line, colour.outputs['Color'], rgba('#FF5A08')), b.inputs['Emission Color'])
    strength = g.m('MULTIPLY', colour.outputs['Alpha'], cool)
    t.links.new(g.m('ADD', strength, g.m('MULTIPLY', line, 4.5)), b.inputs['Emission Strength'])
    return m


def hanging(hidden=None):
    """cubes at the rim of the glass bin that stand still for 30 frames with nothing below them"""
    found = np.zeros(CUBES, bool)
    shown = np.ones(CUBES, bool) if hidden is None else ~hidden
    for f in range(60, PANE + 1, 10):
        p, before = CUBE_P[f - 1], CUBE_P[f - 31]
        still = shown & LIVE[f - 31] & (np.linalg.norm(p - before, axis=1) < .3) & (p[:, 2] > -11.5) & (p[:, 2] < -6.0)
        solid = np.concatenate([p[LIVE[f - 1] & shown], MARBLE_P[f - 1, BORN < f]])
        for i in np.nonzero(still)[0]:
            d = solid - p[i]
            below = (np.hypot(d[:, 0], d[:, 1]) < .75) & (d[:, 2] < -.35) & (d[:, 2] > -.95)
            found[i] |= not below.any()
    return found


def too_close():
    """cubes that fly past the lens before the finale or were thrown out by the solver: a handful of 4,700"""
    near = np.zeros(CUBES, bool)
    for eye, _, _ in RIG.path.values():
        d = np.linalg.norm(CUBE_P[:BURST] - eye[:BURST, None], axis=2)
        near |= ((d < 14) & LIVE[:BURST]).any(0)
    near |= ((np.linalg.norm(np.diff(CUBE_P, axis=0), axis=2) > 3.5) & LIVE[1:]).any(0)     # thrown out by the solver
    on_edge = (CUBE_P[:BURST, :, 2] > 9.5) & (CUBE_P[:BURST, :, 1] < -9) & LIVE[:BURST]
    near |= on_edge.sum(0) > 40                 # came to rest on the edge of the invisible hopper front
    out = near.copy()
    for _ in range(4):                          # a hidden cube may have carried another one
        stuck = hanging(out)
        if not stuck.any():
            break
        out |= stuck
    say('cubes left out', int(near.sum()), 'hidden at the rim of the bin', int(out.sum() - near.sum()),
        'still hanging in the picture', int(hanging(out).sum()))
    return out


def build_voxels():
    voxel = mesh('voxel', [('box', (1, 1, 1), (0, 0, 0), voxel_material())], .085)
    round_normals(voxel)
    r = seeded(31)
    colour = COLOUR.copy()
    # two thirds of the gift paper is only a skin: it vanishes at the burst and shows confetti colours
    skin = np.nonzero((KIND == 0) & (r.random(CUBES) < .62) & (np.abs(OFFSET).max(1) > 2.9 * CUBE))[0]
    paper = colour[skin].copy()
    confetti = np.array([srgb(h) for h in ('#FF8A1F', '#FFD21F', '#2FD15A', '#1FB6FF', '#3D5BFF', '#B03DFF')])
    colour[skin, :3] = confetti[r.integers(0, 6, len(skin))]
    size = np.where(COLUMN <= GIFT_POP, .745, 0) * np.ones((1, len(skin)))
    never = np.full(len(skin), 9999.)
    play('gift_paper', voxel, HELD_P[:, skin], HELD_Q[:, skin], size, paper, dict(released=never, seam=never))
    size = np.full((FRAMES, CUBES), .735, 'f4')
    size[:, too_close()] = 0
    for toy_, first in ((1, LAND1 - 40), (2, RAM_UP + 5)):
        size[:first, PART[toy_]] = 0
    play('voxels', voxel, CUBE_P, CUBE_Q, size, colour, dict(released=REL, seam=SEAM))
    return voxel


def marble_material():
    """amber glass with a golden heart: light upper half, dark lower half and rim, one small highlight"""
    m = mat('marble', attr=True, rough=.13, metal=.85, coat=.6)
    t, g, b = nodes(m)
    colour = instance_value(g, 'col', None)
    rim = g('ShaderNodeLayerWeight', .42, out='Facing')
    up = g('ShaderNodeSeparateXYZ', g('ShaderNodeNewGeometry', out='Normal'), out=2)
    lit = _ss(g, up, -.75, .55, .0, 1.)
    body = _mix(g, lit, darker(g, colour.outputs['Color'], (.30, .10, .03)), colour.outputs['Color'])
    body = _mix(g, _ss(g, rim, .45, .98), body, rgba('#3A1402'))
    t.links.new(body, b.inputs['Base Color'])
    t.links.new(colour.outputs['Color'], b.inputs['Emission Color'])
    heart = g.m('MULTIPLY', _ss(g, rim, .0, .80, 1., .0), g.m('ADD', .25, g.m('MULTIPLY', lit, .75)))
    glow = g.m('ADD', .0, g.m('MULTIPLY', colour.outputs['Alpha'], .9))
    t.links.new(g.m('MULTIPLY', heart, glow), b.inputs['Emission Strength'])
    return m


def build_marbles():
    r = seeded(32)
    me = mesh('marble', [('ball3', (.82,) * 3, (0, 0, 0), marble_material())])
    colour = np.array([(*srgb(h), .12) for h in ('#FFC23A', '#FFAE22', '#FFD36A')])[r.integers(0, 3, MARBLES)]
    colour[r.random(MARBLES) < .12, 3] = 1.
    grow = np.clip((COLUMN - BORN[None] + 1) / 3, 0, 1)
    play('marbles', me, MARBLE_P, MARBLE_Q, grow, colour)


def core_material():
    """black-orange crust with glowing veins; the heat follows the story"""
    m = mat('core', srgb('#FF7A00'), .25, coat=.6)
    t, g, b = nodes(m)
    veins = g('ShaderNodeTexVoronoi', feature='DISTANCE_TO_EDGE', out='Distance',
              ins={'Vector': g('ShaderNodeTexCoord', out='Object'), 'Scale': .62})
    line = g.m('ADD', _ss(g, veins, .10, .015), g.m('MULTIPLY', _ss(g, veins, .30, .0), .35))
    heat = g('ShaderNodeValue')
    t.links.new(_mix(g, line, rgba('#FF6A00'), rgba('#FFD36A')), b.inputs['Emission Color'])
    t.links.new(g.m('ADD', .75, g.m('MULTIPLY', line, heat)), b.inputs['Emission Strength'])
    keys_ = [(1, 1.), (CRACK2, 1.), (JAM, 1.5)]
    for t_, v in zip(TAPS, (2.2, 3., 4.)):
        keys_ += [(t_, v * .7), (t_ + 2, v * 1.5), (t_ + 10, v)]
    keys_ += [(HOLD, 4.), (BURST - 1, 1.2), (BURST, 7.), (BURST + 40, 2.5), (BURST + 70, .8)]
    key_value(heat.node, keys_)
    return m


def build_core():
    """whole until BURST, then a bowl that stays open towards the viewer until the last marble has left it"""
    m = core_material()
    me = mesh('core', [('ball5', (2 * CORE,) * 3, (0, 0, 0), m)])
    for v in me.vertices:
        n = v.co.normalized()
        v.co = n * (CORE + .16 * (abs(mnoise.noise(n * 2.3)) * 2 - .5))
    core = obj('core', me, col='PLAYBACK')
    turn = np.cumsum(.004 + .10 * np.abs(np.gradient(ANGLE)) * (T > REST))
    frames = range(RAM_UP + 4, BURST + 1)
    key_all(core, 'location', lambda f: (float(CORE_X[f]), 0, float(CORE_Z[f])), frames)
    key_all(core, 'rotation_euler', lambda f: (.4 + float(turn[f]), .2, 0), frames)
    key_visible(core, (1, False), (RAM_UP + 5, True), (BURST, False))

    inside = lamp_glass('core_inside', '#FFC23A', 2.4)
    b = bmesh.new()
    b.from_mesh(me)
    r = seeded(33)
    jag = r.uniform(-.20, .20, 40)
    opening = Vector((0, -.62, .78)).normalized()
    side = Vector((1, 0, 0))
    third = opening.cross(side)
    lid = []
    for face in b.faces:
        n = face.calc_center_median().normalized()
        a = math.atan2(n.dot(third), n.dot(side)) % (2 * math.pi)
        if n.dot(opening) > .16 + jag[int(a / (2 * math.pi) * 40) % 40]:
            lid.append(face)
    bmesh.ops.delete(b, geom=lid, context='FACES')
    copy = bmesh.ops.duplicate(b, geom=b.faces[:] + b.edges[:] + b.verts[:])['geom']
    for q in copy:
        if isinstance(q, bmesh.types.BMVert):
            q.co = q.co * .86
        elif isinstance(q, bmesh.types.BMFace):
            q.material_index = 1
            q.normal_flip()
    bowl_mesh = bpy.data.meshes.new('core_bowl')
    b.to_mesh(bowl_mesh)
    b.free()
    bowl_mesh.materials.clear()
    bowl_mesh.materials.append(m)
    bowl_mesh.materials.append(inside)
    bowl = obj('core_bowl', bowl_mesh, col='PLAYBACK')
    last = POURED
    end = last + 34
    shiver = r.normal(size=(FRAMES + 1, 3)) * .07

    def place(f):
        gone = max(0, f - last)
        x, y, z = shiver[f]
        return (x, .5 * (1 - math.exp(-(f - BURST) / 4)) + y, Z_CORE + z - .012 * gone ** 1.9)
    key_all(bowl, 'location', place, range(BURST, end))

    def tilt(f):
        recoil = -.16 * math.sin((f - BURST) * .5) * math.exp(-(f - BURST) / 12)
        return (recoil - .010 * max(0, f - last) ** 1.3, shiver[f][1] * .6, 0)
    key_all(bowl, 'rotation_euler', tilt, range(BURST, end))
    key_visible(bowl, (1, False), (BURST, True), (end - 2, False))
    key_glow(inside, ((BURST, 3.4), (BURST + 30, 2.4), (last + 8, 1.6), (end, .5)))


# ============================================================================================ THE GLASS THAT BREAKS
def cut_polygon(poly, a, b):
    """the part of a convex polygon that is nearer to a than to b"""
    n, middle = b - a, (a + b) / 2
    side = (poly - middle) @ n
    out = []
    for i in range(len(poly)):
        j = (i + 1) % len(poly)
        if side[i] <= 0:
            out.append(poly[i])
        if side[i] * side[j] < 0:
            out.append(poly[i] + (poly[j] - poly[i]) * side[i] / (side[i] - side[j]))
    return np.array(out)


def shatter_pattern(r, count=190):
    """Voronoi pieces of the front pane, small round the place where the pressure is highest"""
    half = np.array((BIN_X, (BIN_TOP - BIN_LOW) / 2))
    centre = np.array((1.2, -1.0))
    a, d = r.uniform(0, 2 * math.pi, count * 3), 13 * r.random(count * 3) ** 1.15
    p = centre + np.stack([np.cos(a) * d, np.sin(a) * d], 1)
    p = p[(np.abs(p) < half * .985).all(1)][:count]
    box = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)]) * half
    pieces = []
    for i in range(len(p)):
        poly = box
        for j in np.argsort(((p - p[i]) ** 2).sum(1))[1:30]:
            poly = cut_polygon(poly, p[i], p[j])
        if len(poly) > 2:
            pieces.append(poly)
    return pieces, centre


def build_breaking_glass():
    """cracks run through the pane in three steps, then 190 pieces fly ahead of the flood"""
    r = seeded(34)
    pieces, centre = shatter_pattern(r)
    y0, z0 = -BIN_Y - .2, (BIN_LOW + BIN_TOP) / 2
    white = lamp_glass('crack_line', '#D8ECFF', .85)
    for step, (low, high) in enumerate(((0, 3.6), (3.6, 7.5), (7.5, 99))):
        me = bpy.data.meshes.new(f'pane_crack_{step + 1}')
        verts, faces = [], []
        for poly in pieces:
            for a, b in zip(poly, np.roll(poly, -1, 0)):
                far = np.linalg.norm((a + b) / 2 - centre)
                if not low <= far < high or a[0] > b[0]:
                    continue
                n = np.array((a[1] - b[1], b[0] - a[0]))
                n = n / (np.linalg.norm(n) + 1e-9) * (.055 if far < 4 else .035)
                faces.append(tuple(range(len(verts), len(verts) + 4)))
                verts += [(q[0], -.09, q[1]) for q in (a - n, b - n, b + n, a + n)]
        me.from_pydata(verts, [], faces)
        me.materials.append(white)
        o = obj(me.name, me, (0, y0, z0), col='PLAYBACK')
        o.visible_shadow = False
        # each ring of cracks stays until its pieces have left
        key_visible(o, (1, False), (PANE - (17, 10, 4)[step], True), (PANE + (0, 2, 3)[step], False))

    glass = thin_glass('glass_shard', body=.02, glints=True)
    rim_ = lamp_glass('glass_shard_edge', '#CFE4F4', .85)     # only the thin broken sides are bright
    store = bpy.data.collections.new('GLASS_SHARDS')
    bpy.data.collections['PROTOTYPES'].children.link(store)
    n = len(pieces)
    middle = np.array([p.mean(0) for p in pieces])
    for i, poly in enumerate(pieces):
        outline = [tuple(q) for q in (poly - middle[i]) * .97]
        temp = bmesh.new()
        front = [temp.verts.new((x, -.035, z)) for x, z in outline]
        back = [temp.verts.new((x, .035, z)) for x, z in outline]
        temp.faces.new(front)
        temp.faces.new(back[::-1])
        for a in range(len(outline)):
            b = (a + 1) % len(outline)
            temp.faces.new((front[a], back[a], back[b], front[b]))
        me = bpy.data.meshes.new(f'shard_{i:03d}')
        temp.to_mesh(me)
        temp.free()
        me.materials.append(glass)
        me.materials.append(rim_)
        for face in me.polygons:
            face.material_index = int(abs(face.normal.y) < .5)
        store.objects.link(bpy.data.objects.new(f'shard_{i:03d}', me))
    # flight: radial from the crack centre, forward, tumbling; then flat on the floor
    x = np.stack([middle[:, 0], np.full(n, y0), z0 + middle[:, 1]], 1)
    away = middle - centre
    far = np.linalg.norm(away, axis=1)
    forward = r.uniform(12, 30, n) * np.exp(-far / 22)
    v = np.stack([away[:, 0] * .9, -forward, 4 + away[:, 1] * .8 + r.uniform(0, 6, n)], 1)
    axis = r.normal(size=(n, 3)) * (1, .4, .6)
    spin, angle = r.uniform(3, 11, n), np.zeros(n)
    flat = qmul(qaxis((0, 0, 1), r.uniform(0, 6.28, n)), qaxis(np.tile((1., 0, 0), (n, 1)), np.full(n, math.pi / 2)))
    lying = np.zeros(n)
    p_, q_, s_ = np.zeros((FRAMES, n, 3), 'f4'), np.zeros((FRAMES, n, 4), 'f4'), np.zeros((FRAMES, n), 'f4')
    q_[..., 0] = 1
    p_[:] = x
    wait = np.minimum(far / 2.6, 4).astype(int)     # the hole opens in the middle, the rim follows
    for f in range(PANE, FRAMES + 1):
        fly = f >= PANE + wait
        q = qaxis(axis, angle)
        q *= np.where((q * flat).sum(1) < 0, -1, 1)[:, None]
        q = q * (1 - lying)[:, None] + flat * lying[:, None]
        p_[f - 1], q_[f - 1], s_[f - 1] = x, q / np.linalg.norm(q, axis=1, keepdims=True), 1
        v[fly, 2] += GRAVITY_LATE / 30
        x = x + v / 30 * fly[:, None]
        down = x[:, 2] < FLOOR + .1
        x[down, 2] = FLOOR + .1
        v[down] *= (.86, .86, -.12)
        spin[down] *= .7
        lying = np.where(down | (lying > 0), np.minimum(lying + .25, 1), lying)
        angle += spin / 30 * fly
    o = play('glass_shards', bpy.data.objects['shard_000'].data, p_, q_, s_, np.ones((n, 4), 'f4'))
    tree = o.modifiers[0].node_group
    number = tree.nodes.new('GeometryNodeInputIndex')
    source = tree.nodes.new('GeometryNodeCollectionInfo')
    source.inputs['Collection'].default_value = store
    source.inputs['Separate Children'].default_value = True
    source.inputs['Reset Children'].default_value = True
    spread = next(q for q in tree.nodes if q.bl_idname == 'GeometryNodeInstanceOnPoints')
    tree.links.new(source.outputs[0], spread.inputs['Instance'])
    tree.links.new(number.outputs[0], spread.inputs['Instance Index'])
    spread.inputs['Pick Instance'].default_value = True
    o.visible_shadow = False
    return x


# ===================================================================================================== THE WORKSHOP
WALL_Y, SHELF_Y, SHELF_Z = 46., 35., (-21., -9.4, 2.2)
SHELF_X, SHELF_COLUMNS, SHELF_STEP = 5., 16, 10.4
HANGING = [(-14, 22, 21), (10, 24, 21), (34, 22, 21), (58, 24, 21), (-38, 24, 21), (-62, 24, 21), (22, 30, 27),
           (-2, 30, 27), (46, 30, 27), (-26, 30, 27)]
FAN = (29., 41., 15.)


def build_hall():
    floor = concrete('concrete_oily', '#565A60', '#33363B', .9)
    wall = concrete('concrete_wall', '#4C525B', '#2C3139')
    obj('floor', mesh('floor', [('box', (400, 400, 1), (0, 0, 0), floor)]), (0, 0, FLOOR - .5))
    obj('back_wall', mesh('back_wall', [('box', (400, 1, 140), (0, 0, 0), wall)]), (0, WALL_Y, 40))
    parts = []
    for x in range(-110, 125, 22):
        parts += [('box', (2.4, .5, 120), (x, WALL_Y - 2.6, 38), DARK),
                  ('box', (.6, 2.2, 120), (x, WALL_Y - 1.6, 38), DARK)]
    parts += [('box', (260, .7, .5), (10, WALL_Y - 3.4, z), DARK) for z in (24, 25.6)]
    for i, x in enumerate(np.arange(-118, 136, 2.2)):
        parts.append(('box', (.4, .5, 2.2), (x, WALL_Y - 3.4, 24.8), DARK, (0, .7 if i % 2 else -.7, 0)))
    width = SHELF_COLUMNS * SHELF_STEP
    for z in SHELF_Z:
        parts += [('box', (width, 7.4, .6), (SHELF_X, SHELF_Y, z - .3), RUST),
                  ('box', (width, .5, 1.1), (SHELF_X, SHELF_Y - 3.8, z - .5), HAZARD)]
    for i in range(SHELF_COLUMNS + 1):
        x = SHELF_X - width / 2 + i * SHELF_STEP
        parts += [('box', (.7, .7, 37), (x, SHELF_Y + y, -5), DARK) for y in (-3.6, 3.6)]
    obj('hall_steel', solid('hall_steel', parts, .06, 1))


def radius(*v):
    return math.sqrt(sum(q * q for q in v))


def beach_ball(c1, c2):
    return lambda i, j, k: (c1 if math.sin(math.atan2(j, i) * 3) > 0 else c2) if radius(i, j, k) < 6.3 else None


def present(paper, ribbon):
    def cell(i, j, k):
        if max(abs(i), abs(j)) > 5 or k > 4:
            return None
        return ribbon if i == 0 or j == 0 or k == 3 else paper
    return cell


def dice(i, j, k):
    if max(abs(i), abs(j), abs(k)) > 5:
        return None
    front = j == -5 and (abs(i), abs(k)) in ((3, 3), (0, 0))
    top = k == 5 and (abs(i), abs(j)) == (3, 3)
    left = i == -5 and (j, k) in ((3, 3), (-3, -3), (0, 0))
    return '#20242B' if front or top or left else '#F3F1EA'


def strawberry(i, j, k):
    if k in (5, 6) and radius(i, j) < 5.4 and (i * j) % 3 == 0:
        return '#3FAE3A'
    r = 5.6 * math.sqrt(max(0, 1 - ((k - 1) / 7.) ** 2)) * (1 if k > 0 else (k + 7) / 7.)
    if k > 5 or radius(i, j) > r:
        return None
    return '#FFE28A' if (i * 3 + j + k * 5) % 11 == 0 else '#F0213A'


def saturn(i, j, k):
    if radius(i, j, k) < 4.2:
        return '#F2B35A' if k % 3 else '#D98A3A'
    if k == 0 and 4.9 < radius(i, j) < 6.8:
        return '#BFA5FF' if radius(i, j) < 5.7 else '#8E6BFF'
    return None


def rocket(i, j, k):
    r = 2.8 if k < 2 else 2.8 * (7 - k) / 5
    if k > -5 and radius(i, j) < r + .3 and not (j < -1 and i == 0 and k == 0):
        return '#F4F6FA' if k < 2 else '#FF3B30'
    if radius(i, j) < 3.2 and k == 0 and j < 0:
        return '#1FA8FF'
    return '#FF3B30' if k < -2 and (i == 0 or j == 0) and radius(i, j) < 5.4 - .5 * (k + 6) else None


def donut(i, j, k):
    if math.hypot(math.hypot(i, k) - 4.3, j) > 2.4:
        return None
    if j >= 0:
        return '#D9913F'
    return '#FFE94A' if (i * 5 + k * 3 + j) % 7 == 0 else '#FF5FA8'


def cupcake(i, j, k):
    r = radius(i, j)
    if k < -1 and r < 3.4 + (k + 6) * .3:
        return '#7FD8FF' if (i + j) % 2 else '#4AA8FF'
    if -1 <= k < 5 and r < 5.4 - (k + 1) * .95:
        return '#FFB3D1'
    return '#FF2E4D' if k in (5, 6) and r < 1.3 else None


def visible_cells(fn, r=6):
    """only cubes that can be seen from the front, the sides or above"""
    span = range(-r, r + 1)
    full = {(i, j, k): fn(i, j, k) for i in span for j in span for k in span}
    full = {p: c for p, c in full.items() if c}
    sides = ((1, 0, 0), (-1, 0, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
    return [(p, c) for p, c in full.items() if any((p[0] + a, p[1] + b, p[2] + d) not in full for a, b, d in sides)]


def still_voxels(name, points, colours, sizes, turns, prototype, col='SET'):
    """thousands of resting cubes as one object: point cloud plus Instance on Points"""
    me = bpy.data.meshes.new(name)
    me.from_pydata(points, [], [])
    colours = np.concatenate([np.array(colours, 'f4'), np.zeros((len(points), 1), 'f4')], 1)
    me.attributes.new('col', 'FLOAT_COLOR', 'POINT').data.foreach_set('color', colours.ravel())
    me.attributes.new('size', 'FLOAT', 'POINT').data.foreach_set('value', np.array(sizes, 'f4'))
    me.attributes.new('turn', 'FLOAT', 'POINT').data.foreach_set('value', np.array(turns, 'f4'))
    o, g, source, done = gn_object(name, me, col)
    value = lambda key_: g('GeometryNodeInputNamedAttribute', data_type='FLOAT', ins={'Name': key_})
    turn = g('FunctionNodeEulerToRotation', g('ShaderNodeCombineXYZ', 0., 0., value('turn')))
    cube = g('GeometryNodeObjectInfo', bpy.data.objects[prototype], out='Geometry')
    done(g('GeometryNodeInstanceOnPoints', source, ins={'Instance': cube, 'Rotation': turn, 'Scale': value('size')}))
    LOG[name] = len(points)
    return o


def build_shelf_toys(voxel):
    """toys that wait for their turn; nearly black until golden light reaches them"""
    designs = [rocket, saturn, dice, cupcake, present('#7A3DF0', '#FFD23A'), beach_ball('#FF3B30', '#F7F7F2'), donut,
               strawberry, beach_ball('#1FA8FF', '#FFD23A'), present('#12B8A6', '#FFF3D6')]
    cells = [visible_cells(fn) for fn in designs]
    r = seeded(41)
    points, colours, sizes, turns = [], [], [], []
    u = .60
    for level, z in enumerate(SHELF_Z):
        for i in range(SHELF_COLUMNS):
            toy_ = cells[(i * 3 + level * 4) % len(cells)]
            low = min(p[2] for p, _ in toy_)
            a = r.uniform(-.35, .1)
            x0 = SHELF_X + (i + .5 - SHELF_COLUMNS / 2) * SHELF_STEP
            for (x, y, h), c in toy_:
                points.append((x0 + u * (x * math.cos(a) - y * math.sin(a)),
                               SHELF_Y - .2 + u * (x * math.sin(a) + y * math.cos(a)), z + u * (h - low + .5)))
                colours.append(srgb(c))
                sizes.append(u * .97)
                turns.append(a)
    m = toy('voxel_shelf', rough=.30, edge=.20, grad=0)
    t, g, b = nodes(m)
    colour = b.inputs['Base Color'].links[0].from_socket
    awake = g('ShaderNodeValue')
    t.links.new(_mix(g, awake, (.004, .005, .008, 1), colour), b.inputs['Base Color'])
    t.links.new(colour, b.inputs['Emission Color'])
    t.links.new(g.m('MULTIPLY', awake, .10), b.inputs['Emission Strength'])
    key_value(awake.node, ((1, .10), (BURST - 1, .10), (BURST + 6, .5), (BURST + 40, 1.)))
    me = voxel.copy()
    me.name = 'voxel_shelf'
    me.materials[0] = m
    obj('proto_shelf_voxel', me, col='PROTOTYPES')
    still_voxels('shelf_toys', points, colours, sizes, turns, 'proto_shelf_voxel')


def gift_paper():
    """glossy wrapping paper on big voxels; broad soft highlight, darker towards the joints"""
    m = toy('gift_paper_big', rough=.34, edge=.10, grad=0)
    t, g, b = nodes(m)
    b.inputs['Coat Weight'].default_value = .45
    b.inputs['Coat Roughness'].default_value = .22
    grain = clouds(g, 2.2, 3.)
    bump = g('ShaderNodeBump', ins={'Strength': .06, 'Distance': .06, 'Height': grain}, out='Normal')
    t.links.new(bump, b.inputs['Normal'])
    t.links.new(_ss(g, grain, .3, .7, .26, .44), b.inputs['Roughness'])
    return m


def build_giant_gift(voxel):
    """the first toy again, but big enough to bend the hopper; three knocks break its lowest corner open"""
    off, colour = TOYS[0]
    cells = np.round(off / CUBE).astype(int)
    broken = {tuple(c) for _, c, _ in CELLS}
    shown = ((abs(cells).max(1) == 3) | (cells[:, 2] > 3)) & np.array([tuple(c) not in broken for c in cells])
    r = seeded(42)
    shade_ = lambda n: r.uniform(.54, .77, (n, 1))
    me = voxel.copy()
    me.name = 'giant_voxel'
    me.materials[0] = gift_paper()
    obj('proto_giant_voxel', me, col='PROTOTYPES')
    points = [tuple(p) for p in cells[shown] * GIANT]
    n = len(points)
    o = still_voxels('giant_gift', points, colour[shown, :3] * shade_(n), [GIANT * .965] * n, [0] * n, 'proto_giant_voxel',
                     'PLAYBACK')
    frames = range(SLAM - 24, FRAMES + 1)
    key_all(o, 'location', lambda f: giant_pose(f)[0], frames)
    key_all(o, 'rotation_euler', lambda f: giant_pose(f)[1].to_euler(), frames)
    key_visible(o, (1, False), (SLAM - 23, True))

    # the voxels that break out: part of the gift until their knock, then rigid bodies
    k = len(CELLS)
    p, q, size = np.zeros((FRAMES, k, 3), 'f4'), np.zeros((FRAMES, k, 4), 'f4'), np.zeros((FRAMES, k), 'f4')
    for i, (first, cell, _) in enumerate(CELLS):
        for f in F:
            g_ = max(f, SLAM - 24)
            p[f - 1, i], q[f - 1, i] = on_giant(g_, cell), giant_pose(g_)[1].to_quaternion()
        if SIMULATE:
            p[first:, i], q[first:, i] = BODY_P[first:, CUBES + MARBLES + i], BODY_Q[first:, CUBES + MARBLES + i]
    size[SLAM - 24:] = GIANT * .965
    red = np.array([srgb('#E0102A')] * k) * shade_(k)
    play('giant_cells', me, p, q, size, red)

    # a second layer of golden voxels. It is dark; it glows at the broken corner, and for 8 frames per knock its light
    # comes through the joints around that corner
    m = toy('gift_gold', rough=.25, edge=.2, grad=0)
    t, g, b = nodes(m)
    far = instance_value(g, 'far')
    hole, joints = g('ShaderNodeValue'), g('ShaderNodeValue')
    near = g.m('MULTIPLY', _ss(g, far, 3.6, 1.6), hole)
    wide = g.m('MULTIPLY', g.m('EXPONENT', g.m('DIVIDE', far, -1.7)), joints)
    colour_ = instance_value(g, 'col', 'Color')
    t.links.new(colour_, b.inputs['Emission Color'])
    t.links.new(g.m('ADD', near, wide), b.inputs['Emission Strength'])
    first, second, third = KNOCKS
    key_value(hole.node, ((1, 0), (first, 0), (first + 2, 1.1), (second, .8), (second + 2, 1.6), (third, 1.), (third + 2, 2.8),
                          (FRAMES, 1.7)))
    flashes = [(1, 0)]
    for k_, v in zip(KNOCKS, (5, 9, 16)):
        flashes += [(k_ - 1, 0), (k_ + 1, v), (k_ + 3, v * .8), (k_ + 8, 0)]
    key_value(joints.node, flashes)
    me = voxel.copy()
    me.name = 'giant_gold_voxel'
    me.materials[0] = m
    obj('proto_giant_gold', me, col='PROTOTYPES')
    inner = np.array([c for c in np.ndindex(5, 5, 5) if max(abs(q - 2) for q in c) == 2]) - 2
    n = len(inner)
    gold = np.array([srgb(h) for h in ('#FF9A12', '#FFB52A', '#FF8408')])[r.integers(0, 3, n)] * r.uniform(.7, 1.1, (n, 1))
    glow = still_voxels('giant_inside', [tuple(p) for p in inner * GIANT], gold, [GIANT * .95] * n, [0] * n,
                        'proto_giant_gold', 'PLAYBACK')
    far_ = np.linalg.norm(inner - np.array(HOLE), axis=1)
    glow.data.attributes.new('far', 'FLOAT', 'POINT').data.foreach_set('value', far_.astype('f4'))
    glow.parent = o
    key_visible(glow, (1, False), (SLAM - 23, True))
    black = mat('gift_dark', (.004, .003, .003), .9)
    dark = obj('giant_dark', mesh('giant_dark', [('box', (4.2 * GIANT,) * 3, (0, 0, 0), black)]), col='PLAYBACK')
    dark.parent = o
    key_visible(dark, (1, False), (SLAM - 23, True))


def build_giant_lights():
    """warm key from the left, cold rim on the darker side, gold that falls out of the broken corner"""
    everything = ('giant', 'proto_giant')
    # a near lamp: its falloff keeps the big flat faces from looking like paper
    key_ = light('giant_key', 'AREA', (-34, -40, 48), (-4, -14, 18), '#FFD0A0', 12, shadow=False, specular=.5, haze=0.)
    key_power(key_, lambda f: 8500 * (f > SLAM - 24))
    only_for(key_, 'GIANT_KEY', include=everything)
    cold = light('giant_rim', 'AREA', (42, -4, 34), (6, -12, 18), RIM_COLD, 12, shadow=False, specular=.8, haze=0.)
    key_power(cold, lambda f: 3200 * ease(f, SLAM - 24, SLAM - 12))
    only_for(cold, 'GIANT_RIM', include=everything)
    soft = light('giant_side', 'AREA', (46, -34, 26), (4, -10, 20), '#FFE0C8', 16, shadow=False, specular=.4, haze=0.)
    key_power(soft, lambda f: 5200 * ease(f, SLAM - 24, SLAM - 12))
    only_for(soft, 'GIANT_SIDE', include=everything)
    leak = light('giant_leak', 'POINT', (0, 0, 0), colour='#FF9A28', size=1.2, haze=1.4)
    frames = range(SLAM - 24, FRAMES + 1)
    key_all(leak, 'location', lambda f: tuple(on_giant(f, HOLE) + (0, -1.0, -1.4)), frames)
    key(leak.data, 'energy', 1, 0)
    for f in frames:
        gust = sum((9000, 16000, 34000)[n] * math.exp(-(f - k) / 6.) for n, k in enumerate(KNOCKS) if f > k)
        key(leak.data, 'energy', f, gust + 8000 * ease(f, KNOCKS[0], KNOCKS[0] + 4))
    linear(leak.data)


def build_props():
    parts = []
    barrels = ((27, 9, BLUE), (32.5, 12, RED), (29.5, 15, BLUE), (38, 7, RUST), (-28, 14, RED), (-33, 11, BLUE),
               (46, 16, BLUE), (-44, 6, RUST), (-49, 10, RED))
    for x, y, m in barrels:
        parts.append(('cyl32', (4.6, 4.6, 7), (x, y, FLOOR + 3.5), m))
        parts += [('cyl32', (4.8, 4.8, .35), (x, y, FLOOR + z), m) for z in (.3, 2.4, 4.7, 6.9)]
    parts += [('box', (7, 7, 6), (47, 5, FLOOR + 3), GRAPHITE, (0, 0, .3)),
              ('box', (5, 5, 4.4), (46.5, 5.4, FLOOR + 8.2), RUST, (0, 0, .1)),
              ('box', (8, 7, 6.5), (-57, 4, FLOOR + 3.25), GRAPHITE, (0, 0, -.2)),
              ('box', (4.2, 6, 5.5), (18.8, -1, -6), DARK), ('cyl32', (4.4, 4.4, 7), (21.5, -1, -4.6), RED, Y90),
              ('box', (6, 7, 7), (20.5, 0, FLOOR + 3.5), GRAPHITE)]
    parts += [('cyl32', (4.9, 4.9, .3), (19.4 + i, -1, -4.6), DARK, Y90) for i in range(6)]
    obj('props', solid('props', parts, .09))
    shades = []
    for x, y, z in HANGING:
        shades += [('cone.25', (5, 5, 2.6), (x, y, z), GRAPHITE), ('cyl8', (.16, .16, 40), (x, y, z + 21), DARK)]
    obj('hanging_lamps', solid('hanging_lamps', shades, .04, 1))
    bulbs = [('ball3', (1.7, 1.7, 1.7), (x, y, z - 1.1), BULB) for x, y, z in HANGING]
    obj('hanging_bulbs', mesh('hanging_bulbs', bulbs))


def build_fan():
    sky = lamp_glass('glow_cold_sky', '#6FA0FF', 1.5)
    obj('fan_sky', mesh('fan_sky', [('cyl48', (15, 15, .2), (0, 0, 0), sky, X90)]), (FAN[0], FAN[1] + 2.5, FAN[2]))
    parts = []
    for s in (-1, 1):
        parts += [('box', (18, 1.6, 1.8), (0, 0, s * 8.4), DARK), ('box', (1.8, 1.6, 18), (s * 8.4, 0, 0), DARK)]
    for x in (-4, 0, 4):
        parts += [('box', (.35, .4, 16), (x, -.9, 0), DARK), ('box', (16, .4, .35), (0, -.9, x), DARK)]
    obj('fan_frame', solid('fan_frame', parts, .08), FAN)
    parts = [('cyl24', (3, 3, 1), (0, 0, 0), DARK, X90)]
    for a in np.arange(5) * 2 * math.pi / 5:
        parts.append(('box', (2.9, .16, 6.2), (4.0 * math.sin(a), 0, 4.0 * math.cos(a)), DARK, (.35, a, 0)))
    blades = obj('fan_blades', solid('fan_blades', parts, .03, 1), (FAN[0], FAN[1] + .8, FAN[2]), col='PLAYBACK')
    key_all(blades, 'rotation_euler', lambda f: (0, f * .055, 0), (1, FRAMES))


# ============================================================================================================ LIGHT
LIGHT_FRAMES = sorted({*range(1, FRAMES + 1, 6), *range(JAM - 4, BURST + 30), *range(SLAM - 4, SLAM + 14), FRAMES})


def mains(f):
    """voltage of the hall: sags while the shafts are stuck, flickers with every jolt, returns after the burst"""
    if f < JAM - 2 or f >= BURST + 6:
        return 1.
    if f >= HOLD:
        return .10
    jolt = [math.exp(-(f - a) / 3.) for a in (JAM + 2, JAM + 11, JAM + 20, *TAPS, HOLD - 9) if f >= a]
    return (1 - .62 * ease(f, JAM - 2, JAM + 10)) * (1 - .55 * max(jolt + [0]))


def flare(f):
    """golden light of the core: leaks, grows, is held back, explodes, falls to half so that the cold hall returns"""
    if f <= LAND2 - 30:
        return 0.
    if f >= BURST:
        q = f - BURST
        return 1.6 * math.exp(-q / 9.) + 1.25 * (.42 + .58 * math.exp(-max(0, q - 12) / 14.))
    if f >= HOLD:
        return .22
    a = .05 * ease(f, CRACK2, CRACK2 + 20) + .28 * ease(f, CRACK3, CRACK3 + 25) + .35 * ease(f, REST, JAM)
    a *= 1 + .15 * math.sin(f * 1.7)
    return a + .25 * sum(math.exp(-(f - t) / 6.) for t in TAPS if f >= t >= JAM)


def shade(f):
    """shadow of the giant: it slides over everything and stays"""
    return 1 - .62 * ease(f, SHADOW, SLAM - 6) + .34 * ease(f, SLAM, SLAM + 10)


def warm(f):
    """share of gold in the hall after the burst"""
    return 0. if f < BURST else min(1., flare(f) / 1.25)


def light(name, kind, loc, target=None, colour='#FFFFFF', size=1., cone=.6, shadow=True, specular=1., haze=1.):
    d = bpy.data.lights.new(name, kind)
    d.color = srgb(colour)
    d.use_shadow = shadow
    d.specular_factor = specular
    d.volume_factor = haze                      # 0: the lamp does not show up as a bright patch in the haze
    if kind == 'AREA':
        d.size = size
    else:
        d.shadow_soft_size = size
    if kind == 'SPOT':
        d.spot_size = cone
    o = obj(name, d, loc, col='LIGHTS')
    if target:
        o.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
    return o


def key_power(o, power, frames=LIGHT_FRAMES):
    for f in frames:
        key(o.data, 'energy', f, power(f))
    linear(o.data)


def only_for(o, name, include=(), exclude=()):
    """light linking: the lamp reaches only `include`, or everything except `exclude`"""
    c = bpy.data.collections.new(name)
    chosen = include or exclude
    for q in bpy.data.objects:
        if q.type == 'MESH' and q.name.startswith(tuple(chosen)):
            c.objects.link(q)
    o.light_linking.receiver_collection = c
    if exclude:
        for q in c.collection_objects:
            q.light_linking.link_state = 'EXCLUDE'


def build_reflections():
    """the world is a dark room with five soft panels, so that the metal has something to mirror"""
    world((.09, .10, .135), 1.0)
    t = sc.world.node_tree
    g = G(t)
    ray = g('ShaderNodeTexCoord', out='Generated')
    total = (.075, .085, .115, 1)
    panels = (((-.75, -.25, .62), '#FFC48A', 2.6, .90, .975), ((.80, .35, .45), '#7FA6FF', 2.2, .91, .97),
              ((-.25, -.95, .10), '#FFD9B0', .9, .93, .985), ((.55, -.80, .05), '#9FB8E8', .8, .94, .985),
              ((0, -.35, .94), '#FFE0B8', 1.1, .95, .985))
    for direction, colour, strength, a, b in panels:
        n = Vector(direction).normalized()
        spot_ = _ss(g, g.vm('DOT_PRODUCT', ray, tuple(n), out='Value'), a, b)
        panel = _mix(g, spot_, (0, 0, 0, 1), (*[q * strength for q in srgb(colour)], 1))
        total = _mix(g, 1., total, panel, 'ADD')
        total.node.clamp_factor = True
    gold = g('ShaderNodeValue')
    total = _mix(g, gold, total, darker(g, total, (1.5, .98, .50)))
    background = t.nodes['Background']
    t.links.new(total, background.inputs['Color'])
    key_value(gold.node, ((1, 0.), (BURST - 1, 0.), (BURST + 4, 1.), (BURST + 20, .8), (BURST + 50, .15), (FRAMES, .1)))
    strength = background.inputs['Strength']
    for f in LIGHT_FRAMES:
        strength.default_value = (.35 + .65 * mains(f) + .4 * max(0, warm(f) - .45)) * (.55 + .45 * shade(f))
        strength.keyframe_insert('default_value', frame=f)


def build_lights():
    build_reflections()
    fog_box('haze', srgb(HAZE[0]), HAZE[1], (190, 86, 66), (0, 1, 11), .45, 14, 170)
    aim = (0, 0, 0)
    main = light('key_tungsten', 'SPOT', (-25, 9, 38), (.5, -1, 1), KEY_WARM, 1.0, .62)
    key_power(main, lambda f: KEY_POWER * mains(f) * shade(f))
    fill = light('fill_warm', 'AREA', (-34, -46, 14), (0, 0, -3), FILL_WARM, 26, specular=.25)
    key_power(fill, lambda f: FILL_POWER * mains(f) * (.5 + .5 * shade(f)))
    rim_ = light('rim_cold', 'AREA', (34, 20, 20), aim, RIM_COLD, 12, haze=0.)
    key_power(rim_, lambda f: RIM_POWER * mains(f) * (1 + .5 * (f > BURST + 20)))
    fan = light('fan_cold', 'SPOT', (FAN[0], FAN[1] - 1.2, FAN[2] + 1), (-6, -30, -22), '#7FA6FF', .6, .75)
    key_power(fan, lambda f: FAN_POWER * mains(f))
    # The cubes fall past this lamp. With shadows the whole bin flickers, so it has none.
    strip = light('bin_strip', 'AREA', (0, -8.4, -9.0), (0, 1, -20), '#FFE6C4', shadow=False)
    strip.data.shape = 'RECTANGLE'
    strip.data.size, strip.data.size_y = 19, 1.2
    key_power(strip, lambda f: BIN_POWER * mains(f))
    for (x, y, z), side in zip(CAGES, ('left', 'right')):
        cage = light(f'cage_{side}', 'POINT', (x, y - 1.6, z - .4), colour='#FFB062', size=.8)
        key_power(cage, lambda f: 2600 * mains(f))
    for i, x in enumerate((-58, -32, -6, 26, 52)):
        shelf = light(f'shelf_{i + 1}', 'SPOT', (x, 20, 20), (x + 2, SHELF_Y - 4, -8), '#FFB878', .8, 1.5)
        key_power(shelf, lambda f: 15000 * (mains(f) + 2.6 * (f >= BURST) * ease(f, BURST, BURST + 12)))
    for m, power in ((BULB, 6.), (STRIP, 3.), (CAGE_BULB, 2.2)):
        key_glow(m, [(f, power * max(.12, mains(f))) for f in LIGHT_FRAMES])
    build_core_light()
    build_marble_lights()
    build_giant_lights()
    build_beacon()


def build_core_light():
    """gold from inside the machine; after the burst the lamp sinks in front of the bin and lights the floor"""
    core = light('core_gold', 'POINT', (0, 0, Z_CORE), colour='#FF8C1C', size=2.2)
    key(core.data, 'energy', 1, 0)
    for f in range(LAND2 - 31, FRAMES + 1):
        low = ease(f, BURST + 16, BURST + 60)
        power = CORE_POWER if f < BURST else CORE_POWER * (2.1 - 1.5 * low) * shade(f)
        z = CORE_Z[min(f, BURST - 1)] + (1.5 if f < BURST else 4 - 14 * low)
        key(core.data, 'energy', f, power * flare(f))
        key(core, 'location', f, (0, -3.4 if f < BURST else -4.5 - 13 * low, float(z)))
    for f, on in ((1, True), (BURST + 40, True), (BURST + 41, False)):    # later a cube close to the lamp darkens the shafts
        core.data.use_shadow = on
        core.data.keyframe_insert('use_shadow', frame=f)
    only_for(core, 'NOT_LIT_BY_CORE', exclude=('core', 'marbles', 'proto_marbles', 'giant', 'proto_giant'))
    flood = light('flood_gold', 'AREA', (0, -64, 32), (0, -10, -8), '#FFA83C', 26, specular=.3)
    key_power(flood, lambda f: FLOOD_POWER * warm(f) * shade(f))
    only_for(flood, 'NOT_LIT_BY_FLOOD', exclude=('giant', 'proto_giant'))


def build_marble_lights():
    """one small warm lamp for a sharp highlight and one cold lamp for the shadow side, both only for the marbles"""
    marbles = ('marbles', 'proto_marbles')
    spark = light('marble_key_warm', 'SPOT', (-30, -52, 44), (0, -14, -6), '#FFD9A0', .2, 1.1,
                  shadow=False, specular=1.1, haze=0.)
    cold = light('marble_rim_cold', 'AREA', (30, 6, 14), (0, -22, -14), RIM_COLD, 9, shadow=False, specular=.7,
                 haze=0.)
    key_power(spark, lambda f: 130000 * (f >= BURST) * (.5 + .5 * shade(f)))
    key_power(cold, lambda f: 60000 * (f >= BURST))
    only_for(spark, 'MARBLES_KEY', include=marbles)
    only_for(cold, 'MARBLES_RIM', include=marbles)


def build_beacon():
    turn = .21                                  # radians per frame
    pivot = obj('beacon_turn', None, (12.6, -7.0, 8.3), col='LIGHTS')
    key_all(pivot, 'rotation_euler', lambda f: (0, 0, f * turn), (1, FRAMES))
    for q, side in enumerate(('a', 'b')):
        beam = light(f'beacon_{side}', 'SPOT', (0, 0, 0), None, '#FF6A10', .3, .85)
        beam.parent = pivot
        beam.rotation_euler = (math.radians(84), 0, math.radians(180 * q))
        for f, v in ((1, 0), (JAM + 3, 0), (JAM + 8, 1), (HOLD, 1), (HOLD + 1, 0)):
            key(beam.data, 'energy', f, 90000 * v)
    glow = [(1, .22), (JAM + 3, .22)]
    glow += [(f, 1.2 + 2.2 * max(0, math.cos(2 * f * turn + 1.2)) ** 2) for f in range(JAM + 6, HOLD, 2)]
    key_glow(BEACON, glow + [(HOLD, .05), (BURST, .22)])


def keep_hue():
    """compositor, after the bloom: very bright orange turns gold instead of lemon. Divide by the largest channel, add
    a little warm light where something was cut off (not for pure red), and white only in the hottest centre"""
    t = sc.compositing_node_group
    g = G(t)
    out = next(n for n in t.nodes if n.bl_idname == 'NodeGroupOutput')
    source = out.inputs[0].links[0].from_socket
    split = t.nodes.new('ShaderNodeSeparateXYZ')
    t.links.new(source, split.inputs[0])
    red, green, blue = split.outputs[:3]
    top = g.m('MAXIMUM', 1., g.m('MAXIMUM', red, g.m('MAXIMUM', green, blue)))
    k = g.m('DIVIDE', 1., top)
    orange = g.m('MULTIPLY', g.m('SUBTRACT', g.m('MULTIPLY', green, k), .05), 9.)
    orange = g.m('MINIMUM', 1., g.m('MAXIMUM', 0., orange))
    over = g.m('MULTIPLY', g.m('SUBTRACT', 1., k), orange)
    hottest = g.m('MINIMUM', 1., g.m('MAXIMUM', 0., g.m('DIVIDE', g.m('SUBTRACT', top, 4.5), 8.)))
    white = g.m('MULTIPLY', g.m('MULTIPLY', .55, orange), hottest)

    def scale(a, factor):
        n = t.nodes.new('ShaderNodeVectorMath')
        n.operation = 'SCALE'
        if isinstance(a, tuple):
            n.inputs[0].default_value = a
        else:
            t.links.new(a, n.inputs[0])
        t.links.new(factor, n.inputs['Scale'])
        return n.outputs[0]

    def add(a, b):
        n = t.nodes.new('ShaderNodeVectorMath')
        t.links.new(a, n.inputs[0])
        t.links.new(b, n.inputs[1])
        return n.outputs[0]
    t.links.new(add(add(scale(source, k), scale((.05, .40, .02), over)), white), out.inputs[0])


# ======================================================================================================== PARTICLES
class Bits:
    """thousands of small ballistic pieces with air drag, all steps in numpy; streak=True turns the long axis into the
    flight direction and makes fast pieces longer"""
    def __init__(s, name, me, streak=False):
        s.name, s.me, s.streak, s.rows = name, me, streak, []

    def emit(s, frame, place, speed, size, life, colour=(1, 1, 1), pull=22., drag=1.2):
        n = len(place)
        column = lambda q: np.broadcast_to(np.asarray(q, float), (n,))[:, None]
        s.rows.append(np.concatenate([column(frame), place, speed, column(size), column(life),
                                      np.broadcast_to(colour, (n, 3)), column(pull), column(drag)], 1))

    def build(s, r, shadow=False):
        d = np.concatenate(s.rows)
        d = d[(d[:, 0] >= 2) & (d[:, 0] < FRAMES)]
        n = len(d)
        born, x, v, size, life = d[:, 0], d[:, 1:4].copy(), d[:, 4:7].copy(), d[:, 7], d[:, 8] * 30
        colour, pull, drag = d[:, 9:12], d[:, 12], d[:, 13]
        p, q, scale = np.zeros((FRAMES, n, 3), 'f4'), np.zeros((FRAMES, n, 4), 'f4'), np.zeros((FRAMES, n), 'f4')
        axis, spin, phase = r.normal(size=(n, 3)), r.uniform(5, 16, n), r.uniform(0, 6, n)
        for f in F:
            age = (f - born) / life
            on = (f >= born) & (age < 1)
            v[on, 2] -= pull[on] / 30
            v[on] *= np.exp(-drag[on] / 30)[:, None]
            x[on] += v[on] / 30
            low = on & (x[:, 2] < FLOOR + size * .5)
            x[low, 2] = (FLOOR + size * .5)[low]
            v[low] *= (.5, .5, -.3)
            p[f - 1] = x
            scale[f - 1] = np.where(on, size * np.clip((1 - age) * 3, 0, 1), 0)
            if s.streak:
                u = v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-6)
                k = np.stack([1 + u[:, 0], np.zeros(n), -u[:, 2], u[:, 1]], 1)
                k[k[:, 0] < 1e-3] = (0, 0, 1, 0)
                q[f - 1] = k / np.linalg.norm(k, axis=1, keepdims=True)
                scale[f - 1] *= np.clip(np.linalg.norm(v, axis=1) / 12, .25, 1.6)
            else:
                q[f - 1] = qaxis(axis, phase + spin * f / 30)
        play(s.name, s.me, p, q, scale, colour).visible_shadow = shadow


def between(r, n, *limits):
    return np.stack([r.uniform(a, b, n) for a, b in limits], 1)


def sphere_burst(r, n, distance, slow, fast, drift):
    d = r.normal(size=(n, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    return d * distance + (0, 0, Z_CORE), d * r.uniform(slow, fast, n)[:, None] + drift


def build_chips(r):
    """small pieces in the colour of the cube that was torn off"""
    plastic = mat('chip', attr=True, rough=.35, coat=.2)
    chips = Bits('chips', mesh('chip', [('box', (1, .75, .5), (0, 0, 0), plastic)], .12, 1))
    q = r.choice(np.nonzero(KIND == 0)[0], 320)
    chips.emit(REL[q] + 1, PLACE[q], SPEED[q] * 1.1 + between(r, 320, (-7, 7), (-7, 3), (-1, 7)),
               r.uniform(.14, .34, 320), r.uniform(.7, 1.6, 320), COLOUR[q, :3], 16., .9)
    q = np.nonzero((KIND > 0) & NEAR & (r.random(CUBES) < .75))[0]
    n = len(q)
    fly = np.stack([SIDE[q] * r.uniform(-2, 6, n), r.uniform(-9, 3, n), r.uniform(3, 13, n)], 1)
    chips.emit(REL[q] + r.integers(0, 3, n), PLACE[q], SPEED[q] * .25 + fly, r.uniform(.10, .30, n),
               r.uniform(.5, 1.1, n), COLOUR[q, :3])
    # crust plates: chips on the frame of the crack itself, so picture and sound agree
    q = np.nonzero(PLATE & (r.random(CUBES) < .55))[0]
    n = len(q)
    chips.emit(REL[q], PLACE[q], SPEED[q] + between(r, n, (-6, 6), (-13, -2), (-1, 9)), r.uniform(.12, .34, n),
               r.uniform(.6, 1.1, n), COLOUR[q, :3])
    for f, toy_, n in ((LAND1, 1, 60), (LAND2, 2, 110), (RAM1, 1, 60), (RAM2, 2, 70)):
        q = r.choice(np.nonzero((KIND == toy_) & (REL < f + 26))[0], n)
        a = r.uniform(0, 6.28, n)
        fly = np.stack([np.cos(a) * 9, np.sin(a) * 7 - 4, r.uniform(4, 13, n)], 1) * r.uniform(.5, 1.2, (n, 1))
        chips.emit(f + r.integers(0, 2, n), PLACE[q], fly, r.uniform(.12, .32, n), r.uniform(.5, 1., n), COLOUR[q, :3])
    chips.build(r)
    # crust of the core: glows by itself, because the flash next to it would bleach any lit colour
    crust = Bits('core_crust', mesh('core_crust', [('box', (1, .8, .4), (0, 0, 0), lamp_glass('core_crust', '#FF5A00', 1.5))],
                                    .12, 1))
    p, v = sphere_burst(r, 260, 2.8, 8, 26, (0, -6, 8))
    crust.emit(BURST + r.integers(0, 2, 260), p, v, r.uniform(.2, .75, 260), r.uniform(.5, 1.1, 260), pull=30., drag=.5)
    crust.build(r)


def build_juice(r):
    m = mat('juice', srgb('#E0102A'), .08, coat=1.)
    juice = Bits('juice', mesh('drop', [('ball2', (1, 1, 1), (0, 0, 0), m)]))
    for f, n in ((LAND1, 80), (RAM1, 110), (CRACK1, 260), (CRACK1 + 5, 120)):
        s = np.where(r.random(n) < .5, -1, 1)
        top = 8.5 if f >= CRACK1 else 6
        p = np.stack([s * r.uniform(.5, 3.4, n), r.uniform(-4.2, 0, n), r.uniform(4.6, top, n)], 1)
        v = np.stack([s * r.uniform(0, 9, n), r.uniform(-15, -2, n), r.uniform(3, 14, n)], 1)
        juice.emit(f + r.integers(0, 3, n), p, v, r.uniform(.10, .34, n), r.uniform(.5, 1.0, n))
    q = np.nonzero((KIND == 1) & NEAR & (COLOUR[:, 0] > .5) & (COLOUR[:, 1] < .1))[0]
    n = len(q)
    v = np.stack([SIDE[q] * r.uniform(-3, 6, n), r.uniform(-10, 0, n), r.uniform(3, 12, n)], 1)
    juice.emit(REL[q] + 1, PLACE[q], v, r.uniform(.09, .24, n), r.uniform(.5, .9, n))
    juice.build(r)


def build_sparks(r):
    m = lamp_glass('spark', '#FF8E30', 4.)
    sparks = Bits('sparks', mesh('spark', [('box', (1.0, .085, .085), (0, 0, 0), m)]), True)

    def spray(f, n, power=1., z=4.7):
        s = np.where(r.random(n) < .5, -1, 1)
        p = np.stack([s * 2.8 + r.normal(size=n) * .15, r.uniform(-1.8, .6, n), np.full(n, z)], 1)
        v = np.stack([s * r.uniform(-3, 13, n), r.uniform(-17, 1, n), r.uniform(2, 15, n)], 1) * power
        sparks.emit(f + r.integers(0, 2 if n > 20 else 1, n), p, v, r.uniform(.7, 1.5, n), r.uniform(.25, .75, n),
                    pull=26., drag=1.)
    for f in range(REST, JAM, 3):
        spray(f, 5, .8)
    for f in range(JAM, HOLD):
        spray(f, 6 + int(9 * min(1, abs(ANGLE[f + 1] - ANGLE[f]) / .03)))
    for f, n in ((JAM + 2, 60), (JAM + 11, 45), (JAM + 20, 60), (TAPS[0] + 1, 90), (TAPS[1] + 1, 120),
                 (TAPS[2] + 1, 160), (HOLD - 9, 120)):
        spray(f, n, 1.1)
    p, v = sphere_burst(r, 420, 2.4, 10, 34, (0, -4, 6))
    sparks.emit(BURST + r.integers(0, 3, 420), p, v, r.uniform(.8, 1.8, 420), r.uniform(.4, 1.1, 420), pull=20.)
    for f in range(BURST + POUR, BURST + POUR + 34, 2):
        spray(f, 9, .9, 4.)
    n = 170                                     # the giant gift scrapes along the flaps
    s = np.where(r.random(n) < .5, -1, 1)
    p = np.stack([s * r.uniform(13, 15.5, n), r.uniform(-15, 6, n), r.uniform(6, 8.5, n)], 1)
    v = np.stack([s * r.uniform(2, 20, n), r.uniform(-14, 3, n), r.uniform(1, 15, n)], 1)
    sparks.emit(SLAM + r.integers(0, 3, n), p, v, r.uniform(1., 2., n), r.uniform(.4, 1.0, n), pull=26., drag=1.)
    sparks.build(r)


def build_glass_dust(r):
    m = mat('glass_crumb', srgb('#DDF0FF'), .1, glow=.5, coat=1.)
    dust = Bits('glass_crumbs', mesh('crumb', [('ico', (1, .5, .8), (0, 0, 0), m)]))
    for f, n, power in ((PANE - 17, 24, .3), (PANE - 10, 34, .35), (PANE - 4, 50, .45), (PANE, 420, 1.)):
        p = np.stack([r.uniform(-1, 1, n) * BIN_X * min(1, power + .2), np.full(n, -BIN_Y - .5),
                      r.uniform(BIN_LOW, BIN_TOP, n)], 1)
        v = np.stack([p[:, 0] * .7 + r.normal(size=n) * 3, r.uniform(-34, -6, n), r.uniform(-2, 13, n)], 1) * power
        dust.emit(f + r.integers(0, 2, n), p, v, r.uniform(.07, .24, n), r.uniform(.5, 1.3, n), pull=30., drag=.6)
    dust.build(r)


def build_dust():
    dust = Smoke('dust', srgb('#B9A590'), srgb('#4A4038'), .42, .5)
    u = random.uniform
    for f, n, z in ((LAND1, 10, 5.4), (LAND2, 18, 5.4), (CRACK2 + 2, 10, 4), (CRACK3 + 2, 12, 4)):
        for _ in range(n):
            place = (random.choice((-1, 1)) * u(3, 8), u(1, 8), z)
            dust.emit(f + random.randint(0, 3), place, (u(-7, 7), u(-1, 5), u(1, 4)), .7, u(1.6, 3.0), u(.8, 1.5), .5)
    for f in range(JAM + 6, HOLD, 2):
        place = (random.choice((-1, 1)) * u(9, 12), u(4, 9), 6)
        dust.emit(f, place, (u(-1, 1), 0, u(3, 6)), .5, u(1.8, 3.2), u(.9, 1.6), .55)
    for _ in range(46):                         # ring pressed out from under the giant
        a = u(0, 6.28)
        place = (math.cos(a) * 15, math.sin(a) * 12 - 4, u(5.5, 8))
        speed = (math.cos(a) * u(14, 26), math.sin(a) * u(8, 16), u(0, 5))
        dust.emit(SLAM + random.randint(0, 2), place, speed, 1.2, u(3.0, 5.5), u(.9, 1.7), .6)
    dust.build(floor=None)
    number_points(bpy.data.objects['dust'])


def number_points(o):
    """Pool reads size and rotation by point index after hidden points were deleted; here every point carries its own
    number, and an id for motion blur"""
    t = o.modifiers[0].node_group
    old = [n for n in t.nodes if n.bl_idname == 'GeometryNodeInputIndex']
    n = len(o.data.vertices)
    o.data.attributes.new('slot', 'INT', 'POINT').data.foreach_set('value', np.arange(n, dtype='i4'))
    slot = t.nodes.new('GeometryNodeInputNamedAttribute')
    slot.data_type = 'INT'
    slot.inputs['Name'].default_value = 'slot'
    slot = next(q for q in slot.outputs if q.enabled)
    for socket in [link_.to_socket for node in old for link_ in node.outputs[0].links]:
        t.links.new(slot, socket)
    delete = next(n for n in t.nodes if n.bl_idname == 'GeometryNodeDeleteGeometry')
    source = delete.inputs[0].links[0].from_socket
    t.links.new(G(t)('GeometryNodeSetID', source, ins={'ID': slot}), delete.inputs[0])


# =========================================================================================================== EXPORT
def events():
    """numbers for the overlay and for the sound script"""
    d = dict(n=FRAMES, share=SHARE.round(2).tolist(), pop=GIFT_POP + 1, land1=LAND1, ram1=RAM1, crack1=CRACK1,
             end1=END1, wide=WIDE, ram_up=RAM_UP, drop=DROP, land2=LAND2, ram2=RAM2, crack2=CRACK2, crack3=CRACK3, rest=REST, crumble=CRUMBLE,
             jam=JAM, taps=TAPS, hold=HOLD, burst=BURST, poured=POURED, pane=PANE, cell_lands=CELL_LANDS,
             leak=[int(b) for b in BORN[LEAKING]],
             giant={fmt: [giant_box(fmt, f) for f in range(SLAM - 24, FRAMES + 1)] for fmt in CAMERA}, giant_from=SLAM - 24,
             cracks=[PANE - 17, PANE - 10, PANE - 4], shadow=SHADOW, slam=SLAM, next=NEXT, knocks=KNOCKS,
             spin_end=SPIN_END,
             omega=OMEGA[1:].round(3).tolist(), load=MOTOR_LOAD[1:].round(2).tolist())
    pan = lambda x, width: round(float(np.clip(x / width, -1, 1)), 2)
    d['released'] = [[int(REL[i]), pan(PLACE[i, 0], 10), int(KIND[i])] for i in range(CUBES) if NEAR[i] or KIND[i] == 0]
    if SIMULATE:
        vz = np.diff(CUBE_P[..., 2], axis=0) * 30
        f, i = np.nonzero((vz[1:] - vz[:-1] > 7) & LIVE[2:])
        ok = CUBE_P[f + 1, i, 2] < BIN_TOP + 4
        d['cube_hits'] = [[int(a) + 2, pan(CUBE_P[a + 1, b, 0], 14), int(KIND[b])] for a, b in zip(f[ok], i[ok])]
        dv = np.linalg.norm(np.diff(np.diff(MARBLE_P, axis=0), axis=0), axis=2) * 30
        f, i = np.nonzero((dv > 5) & (COLUMN[2:] > BORN[None] + 1))
        d['marble_hits'] = [[int(a) + 2, pan(MARBLE_P[a + 1, b, 0], 20), round(float(dv[a, b]), 1),
                             int(MARBLE_P[a + 1, b, 2] < FLOOR + 1.2)] for a, b in zip(f, i)]
        step = np.linalg.norm(np.diff(CUBE_P, axis=0), axis=2)
        d['cubes_moving'] = [0] + ((step > .06) & LIVE[1:]).sum(1).tolist()
    return d


def tidy():
    """camera and lamps have their own collections; the empty one of the toolkit goes"""
    old = bpy.data.collections['LIGHT_CAMERA']
    for o in list(old.objects):
        old.objects.unlink(o)
    bpy.data.collections.remove(old)


def main():
    build_machine()
    voxel = build_voxels()
    build_marbles()
    build_core()
    build_breaking_glass()
    build_hall()
    build_shelf_toys(voxel)
    build_giant_gift(voxel)
    build_props()
    build_fan()
    build_lights()
    contact(bounce=True)
    sc.eevee.fast_gi_distance = 14
    bloom(.9, .42, .55)
    keep_hue()
    build_chips(seeded(51))
    build_juice(seeded(52))
    build_sparks(seeded(53))
    build_glass_dust(seeded(54))
    build_dust()
    camera = RIG.build()
    for f, shutter in ((1, .40), (BURST + 6, .40), (BURST + 19, .15), (PANE - 1, .15), (PANE + 6, .22), (FRAMES, .22)):
        sc.render.motion_blur_shutter = shutter
        sc.render.keyframe_insert('motion_blur_shutter', frame=f)
    tidy()
    data = events()
    say('events', {k: len(v) for k, v in data.items() if isinstance(v, list)})
    finish(camera, data, samples=int(ENV('SAMPLES', 24)), shutter=.40)


main()
