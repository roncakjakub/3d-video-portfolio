"""harvest_titan: finish the field before sunset. One continuous take, 840 frames, 9:16 and 16:9 from the same scene.
A toy mower drives one straight lane towards the viewer, grows x9 once, and in the end one machine is as wide as the whole field.
  WHEAT   about 105,000 clumps of 6 stalks; numpy knows the frame each clump is cut, Geometry Nodes swap stalk -> stubble, bend and sway
  CHIPS   flying straw in closed form (start point, speed, drag, landing time), seekable, no cache
  BALES   real rigid bodies, released live from the machines
  TITAN   the burst toy turns into a gold comet, the giant leaps out of the landing point, its slam sends one ring through the whole field
Environment: DRAFT=1 fewer clumps, RESIM=1 ignores the cached bale physics."""
import hashlib, os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from study_light_kit import *
from study_geonodes_lib import points, vs, attr, variants, stable_ids
import kit
S = srgb; sc = start(840, 5); N = kit.N; DRAFT = os.environ.get('DRAFT') == '1'; R = np.random.default_rng(11); pi = math.pi
TAP, STALL, SHRINK, LAST, GO, SLAM, CLEAR, SNIP = 166, 436, 482, 496, 511, 526, 706, 766      # beats of the story on a 120 bpm grid: upgrade, stall, burst, last tap, comet lands, titan slams down, last stalk
HALF, DEEP = 38., 170.; SCARE = np.array([-2., 6.]); BUSH = SCARE + np.array([0, -1.5]); TUFT = 1.24; W0 = 2.8; HUB, RING, LANE = 154., 4.9, -13.               # field x -38..38, y 0..170; the machines are 1, 9 and 27 toys wide; LANE = x of the straight drive
F = np.arange(-40, N + 2); ix = lambda f: int(round(f)) + 40                               # path arrays start 40 frames before the film, so the first frame is already cut
sm = lambda t: np.clip(t, 0, 1) ** 2 * (3 - 2 * np.clip(t, 0, 1))
def gauss(a, w): k = np.exp(-.5 * (np.arange(-3 * w, 3 * w + 1) / w) ** 2); k /= k.sum(); p = np.pad(a, [(3 * w, 3 * w)] + [(0, 0)] * (a.ndim - 1), 'edge'); return np.stack([np.convolve(c, k, 'valid') for c in p.reshape(len(p), -1).T], 1).reshape(a.shape)
def pchip(x, xs, ys):
    """monotone cubic through the keys: no overshoot, no standstill between them"""
    xs, ys = np.asarray(xs, float), np.asarray(ys, float); h = np.diff(xs); d = np.diff(ys) / h; m = np.zeros(len(xs)); s = d[:-1] * d[1:] > 0; w1, w2 = 2 * h[1:] + h[:-1], h[1:] + 2 * h[:-1]; m[1:-1][s] = ((w1 + w2)[s]) / (w1[s] / d[:-1][s] + w2[s] / d[1:][s]); i = np.clip(np.searchsorted(xs, x, 'right') - 1, 0, len(h) - 1); t = np.clip((x - xs[i]) / h[i], 0, 1)
    return (2*t**3-3*t**2+1)*ys[i] + (t**3-2*t**2+t)*h[i]*m[i] + (-2*t**3+3*t**2)*ys[i+1] + (t**3-t**2)*h[i]*m[i+1]

# ---------------------------------------------------------------- paths
def drive(pts, speed, width=10):
    """points -> position and heading per frame; speed = [(frame, units per second)]"""
    p = np.array(pts, float); q = []
    for a, b in zip(p, p[1:]): n = max(2, int(np.linalg.norm(b - a) / .1)); q += list(a + (b - a) * np.linspace(0, 1, n, False)[:, None])
    q = np.array(q + [p[-1]]); q = gauss(q, width); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; v = np.interp(F, *zip(*speed)) / FPS; s = np.r_[0, np.cumsum(v)[:-1]]; x = np.stack([np.interp(s, d, q[:, k]) for k in (0, 1)], 1); y = np.stack([np.interp(s + .6, d, q[:, k]) for k in (0, 1)], 1); h = np.unwrap(np.arctan2(*(y - x).T[::-1])); return x, h, s
XY, HD, DIST = drive([(LANE, 173), (LANE, 90), (LANE, 0)], [(-40, 6.0), (TAP, 6.4), (TAP + 24, 10.4), (300, 11.4), (STALL - 4, 11.8), (STALL + 3, 7), (STALL + 7, 9), (STALL + 16, 0), (N, 0)], 16)          # no turns: the eye rests on the cutter
stop = XY[ix(SHRINK)].copy(); LOG['stall_at'] = [round(float(v), 1) for v in stop]
def last_drive():
    """the toy comes back from the right, mows through the last tuft in front of the pole, turns to the viewer and brakes; the speed is solved so that the last stalk falls at SNIP"""
    lo, hi = 1., 30.
    for _ in range(24):
        v = (lo + hi) / 2; q = drive([(14, 4.5), (4.6, 4.5), (-3.2, 4.5), (-4.7, 4.0), (-5.6, 2.9), (-5.9, 1.2)], [(-40, 0), (708, 0), (712, v), (738, v), (750, 5.6), (772, 5.6), (783, 3.2), (790, 0), (N, 0)], 9)
        if q[0][ix(SNIP), 0] > BUSH[0] - TUFT - .10 + 1.72: lo = v
        else: hi = v
    return q
BXY, BH, BD = last_drive()
fin = F >= SHRINK; back = F >= 705; XY[fin] = stop; HD[fin] = HD[ix(SHRINK)]; DIST[fin] = 0; XY[back] = BXY[back]; HD[back] = BH[back]; DIST[back] = BD[back]
FRONT = 1.72 * W0 / 2.8                                                                    # cutter line ahead of the pivot, in toy units
TY = pchip(F, [-40, 500, GO, SLAM, 541, 560, 578, 610, 640, 665, 694, N], [205, 205, 188, 150, 118, 84, 58, 25, 5, -11, -58, -330])      # cutter line of the titan
TZ = pchip(F, [-40, GO - 1, 521, SLAM, 529, 533, 537, N], [-118, -118, 13, 0, -2.2, .5, 0, 0])                 # it leaps out of the ground behind the crest and comes down with its full weight
LIFT = -4.3 + 12.3 * sm((TY - 26) / -15.)                                                     # the header hops over the scarecrow and the lens

# ---------------------------------------------------------------- wheat: when is every clump cut, by whom
step = .56 if DRAFT else .345; gx, gy = np.meshgrid(np.arange(-HALF, HALF, step), np.arange(0, DEEP, step)); xy = np.stack([gx, gy], -1).reshape(-1, 2) + R.uniform(-.09, .09, (gx.size, 2)) * step / .345; n = len(xy)
tc = np.full(n, 1e6, 'f4'); who = np.full(n, -1); face = np.zeros(n)
def cut(f0, f1, half, depth, front, k, where):
    for f in range(f0, f1):
        h = HD[ix(f)]; d = xy - XY[ix(f)]; u = d[:, 0] * math.cos(h) + d[:, 1] * math.sin(h); v = -d[:, 0] * math.sin(h) + d[:, 1] * math.cos(h); m = (tc > 1e5) & (abs(v) < half) & (u > front - depth) & (u < front) & where; tc[m] = f + (front - u[m]) / depth * .9 - .5; who[m] = k; face[m] = h
tuft = np.hypot(*(xy - BUSH).T) < TUFT + .08 * np.sin(np.arctan2(*(xy - BUSH).T) * 5); crop = ~tuft
def under(f0, half, back, front, k):
    """the grown machine clears the ground under itself in a ring, so the old and the new strip join without a gap"""
    h = HD[ix(f0)]; d = xy - XY[ix(f0)]; u = d[:, 0] * math.cos(h) + d[:, 1] * math.sin(h); v = -d[:, 0] * math.sin(h) + d[:, 1] * math.cos(h)
    m = (tc > 1e5) & (abs(v) < half) & (u > -back) & (u < front) & crop; tc[m] = f0 + 1 + np.hypot(u[m], v[m]) / math.hypot(half, front) * 6; who[m] = k; face[m] = h
old = crop & (xy[:, 0] > LANE + 1.1) & (xy[:, 0] < LANE + 10 + .5 * np.sin(xy[:, 1] * .7)) & (xy[:, 1] > 111 + .8 * np.sin(xy[:, 0] * 1.3)); tc[old] = -50; who[old] = 0; face[old] = pi / 2      # rows mown earlier: the lens looks across them at the toy
cut(-38, TAP + 2, W0 / 2, .9, FRONT, 0, crop); under(TAP, W0 * 4.5, W0 * 4.8, FRONT * 9, 2); cut(TAP + 2, STALL + 18, W0 * 4.5, 5, FRONT * 9, 2, crop)
m = (tc > 1e5) & ~tuft; ramp = TY[ix(N):ix(0):-1]; tc[m] = np.interp(xy[m, 1], ramp, np.arange(N, 0, -1)) - 2 + R.normal(0, .5, m.sum()); tc[m] = np.where(tc[m] < SLAM + 1, SLAM + abs(xy[m, 0]) * .05 + R.uniform(0, 2, m.sum()), tc[m]); who[m] = 3      # what lies under the giant falls when it lands
cut(736, 800, W0 / 2 + .05, .5, FRONT, 4, tuft); LOG['tuft'] = [int(tuft.sum()), int((who == 4).sum()), round(float(tc[tuft].min()), 1), round(float(tc[tuft].max()), 1)]; frac = np.sort(tc); share = np.array([(np.searchsorted(frac, f + .01)) / n for f in range(1, N + 1)]); share[:SNIP - 1] = np.minimum(share[:SNIP - 1], .99); share[SNIP - 1:] = 1; LOG['clumps'], LOG['stalks'] = n, n * 6; LOG['share'] = {f: round(float(share[f - 1] * 100), 1) for f in (1, TAP, STALL + 15, SLAM, 540, 555, 570, 585, 600, 630, 660, CLEAR, SNIP)}

# ---------------------------------------------------------------- day turns into dusk: every painted colour reads this value
SUNZ = -7.                                                                                 # azimuth of the sun, degrees to the right of +Y is negative
def keyed(t, keys, name):
    """value node with its own animation"""
    v = t.nodes.new('ShaderNodeValue'); v.label = name
    for f, x in keys: v.outputs[0].default_value = x; v.outputs[0].keyframe_insert('default_value', frame=f)
    return v.outputs[0]
DUSK = [(1, 0.), (300, .12), (STALL, .34), (GO, .5), (CLEAR, .58), (SNIP, .74), (N - 4, 1.)]
mixc = lambda g, f, a, b: g('ShaderNodeMix', data_type='RGBA', clamp_factor=True, ins={0: f, 6: a, 7: b}, out=2)
c4 = lambda h: (*S(h), 1); mr = lambda g, v, a, b, x=0., y=1.: g('ShaderNodeMapRange', v, a, b, x, y, interpolation_type='SMOOTHSTEP')
HAZE = ('#FFC98A', '#D9728A')
def hazed(m, far=330., start=26., top=.86):
    """air in front of distant things: mixes the finished shading with the colour of the sky near the horizon"""
    t = m.node_tree; out = next(q for q in t.nodes if q.bl_idname == 'ShaderNodeOutputMaterial'); l = out.inputs['Surface'].links
    if not l: return
    s = l[0].from_socket; g = G(t); d = g('ShaderNodeCameraData', out='View Distance'); a = g.m('MULTIPLY', g.m('SUBTRACT', 1.0, g.m('EXPONENT', g.m('DIVIDE', g.m('MAXIMUM', g.m('SUBTRACT', d, start), 0.0), -far))), top); t.links.new(g('ShaderNodeMixShader', a, s, g('ShaderNodeEmission', mixc(g, keyed(t, DUSK, 'dusk'), c4(HAZE[0]), c4(HAZE[1])), .92)), out.inputs['Surface'])
def sky():
    w = bpy.data.worlds.new('evening'); sc.world = w; w.use_nodes = True; t = w.node_tree; g = G(t); b = t.nodes['Background']; du = keyed(t, DUSK, 'dusk'); p = g.vm('NORMALIZE', g('ShaderNodeTexCoord', out='Generated')); x, y, z = g('ShaderNodeSeparateXYZ', p, out=None).outputs[:3]
    t.links.new(mixc(g, du, c4('#E3B4D8'), c4('#9C86F0')), b.inputs[0]); b.inputs[1].default_value = .56
    def ramp(cols): r = g('ShaderNodeValToRGB', g('ShaderNodeMapRange', z, 0., .75), out=None); e = r.color_ramp.elements; [e.new(.5) for _ in cols[2:]]; [(setattr(k, 'position', q), setattr(k, 'color', c4(c))) for k, (q, c) in zip(e, cols)]; return r.outputs[0]
    base = mixc(g, du, ramp([(0, '#FFCF7D'), (.13, '#FFB067'), (.34, '#F47F6B'), (.62, '#CF6293'), (1, '#6E55B8')]), ramp([(0, '#FF9A5C'), (.13, '#F2706A'), (.34, '#B9508A'), (.62, '#5F3F95'), (1, '#29296B')]))
    el = keyed(t, [(1, 11.5), (TAP, 10.8), (STALL, 7.4), (GO, 6.0), (CLEAR, 4.6), (SNIP + 10, 2.2), (N, -1.6)], 'sun height'); er = g.m('RADIANS', el); az = math.radians(-SUNZ); sd = g('ShaderNodeCombineXYZ', g.m('MULTIPLY', g.m('COSINE', er), math.sin(az)), g.m('MULTIPLY', g.m('COSINE', er), math.cos(az)), g.m('SINE', er)); dt = g.m('MAXIMUM', g.vm('DOT_PRODUCT', p, sd, out='Value'), 0.0)
    a = g('ShaderNodeMath', x, y, operation='ARCTAN2'); cl = g('ShaderNodeTexNoise', g('ShaderNodeCombineXYZ', g.m('MULTIPLY', a, 2.4), g.m('MULTIPLY', z, 17.0), g.m('MULTIPLY', g('ShaderNodeValue'), 1.0)), ins={'Scale': 1.5, 'Detail': 4.0, 'Roughness': .52}); band = g.m('MULTIPLY', mr(g, cl, .52, .68), mr(g, z, .03, .12)); base = mixc(g, g.m('MULTIPLY', band, .62), base, mixc(g, du, c4('#FFE3B0'), c4('#FF8E7A')))
    glow = g.m('ADD', g.m('ADD', g.m('MULTIPLY', g.m('POWER', dt, 60.0), .62), g.m('MULTIPLY', g.m('POWER', dt, 7.0), .30)), g.m('MULTIPLY', mr(g, dt, math.cos(math.radians(8.6)), math.cos(math.radians(7.4))), .16)); base = mixc(g, glow, base, mixc(g, du, c4('#FFE79A'), c4('#FFAE5E'))); disc = mr(g, dt, math.cos(math.radians(3.9)), math.cos(math.radians(3.65))); base = mixc(g, disc, base, mixc(g, du, (1.5, 1.25, .62, 1), (1.45, .74, .28, 1)))
    t.links.new(g('ShaderNodeMixShader', g('ShaderNodeLightPath', out='Is Camera Ray'), b.outputs[0], g('ShaderNodeBackground', base, 1.0)), t.nodes['World Output'].inputs[0])
sky()

# ---------------------------------------------------------------- materials
def paint(name, h, rough=.36, coat=.5, grime=.30, glow=0):
    """painted steel: clear coat, darker towards the ground, faint uneven tone"""
    m = mat(name, S(h), rough, glow, coat=coat); t = m.node_tree; g = G(t); b = t.nodes['Principled BSDF']; b.inputs['Coat Roughness'].default_value = .16; nz = g('ShaderNodeTexNoise', g('ShaderNodeTexCoord', out='Object'), ins={'Scale': .55, 'Detail': 3.0}); t.links.new(mixc(g, g.m('MULTIPLY', mr(g, nz, .42, .72), grime), c4(h), (*[c * .45 for c in S(h)], 1)), b.inputs['Base Color']); return m
blue, white, coral = paint('cobalt', '#1E63EE', glow=.07), paint('cab_white', '#FFF4E2', .4), paint('coral', '#FF5A3C', glow=.10); navy = paint('navy', '#1B3F9E'); dark = mat('rubber', S('#33283A'), .75); steel = mat('steel', S('#8C8FA6'), .38, metal=.35, coat=.2); glass = mat('glass', S('#3B5C8C'), .08, coat=1); gold = mat('grain', S('#F5B52E'), .8, glow=.12); lamp = mat('lamp', S('#FFE7A6'), .3, glow=1.6); window = mat('window', S('#FFC45E'), .4, glow=1.2); yellow = paint('stripe', '#FFC22E'); beacon = mat('beacon', S('#FF4A2E'), .3, glow=1.4)

# ---------------------------------------------------------------- machines: one family, more detail at every size
def wheel(name, r, w, k):
    P = [('cyl32', (2 * r, 2 * r, w), (0, 0, 0), dark, (pi / 2, 0, 0)), ('cyl24', (1.1 * r, 1.1 * r, w * 1.06), (0, 0, 0), white, (pi / 2, 0, 0)), ('cyl12', (.42 * r, .42 * r, w * 1.16), (0, 0, 0), coral, (pi / 2, 0, 0))]; L = 14 if k < 3 else 22
    for i in range(L): a = 2 * pi * i / L; P += [('box', (r * .16, w * .52, r * .15), (math.cos(a + s * .12) * r * 1.0, s * w * .25, math.sin(a + s * .12) * r * 1.0), dark, (0, -a - s * .12, s * .35)) for s in (-1, 1)]
    for i in range(6): a = 2 * pi * i / 6; P.append(('box', (r * .10, w * 1.1, r * .10), (math.cos(a) * r * .4, 0, math.sin(a) * r * .4), steel, (0, -a, 0)))
    return mesh(name, P, r * .02, 1)
class Machine:
    """x forward, pivot on the ground between the front wheels; s = 1, 9, 27 (3 ** k)"""
    def __init__(M, name, k):
        s = M.s = 3 ** k; M.k = k; M.name = name; M.root = obj(name, None, col='PLAYBACK'); M.root.rotation_mode = 'XYZ'; P, H = [], []; b = .05 * s if k < 2 else .035 * s
        def B(kind, size, loc, m, rot=None, to=P): to.append((kind, tuple(v * s for v in size), tuple(v * s for v in loc), m) + ((rot,) if rot else ()))
        body = blue
        B('box', (2.1, .95, .28), (-.2, 0, .66), navy); B('box', (1.55, 1.30, .62), (-.35, 0, 1.08), body); B('box', (.62, 1.18, .52), (-1.15, 0, .98), body, (0, -.22, 0)); B('box', (1.60, 1.34, .09), (-.35, 0, .86), white); B('box', (.10, 1.05, .30), (-1.50, 0, .92), dark, (0, -.22, 0))
        B('box', (.92, 1.22, .34), (-.55, 0, 1.52), navy); B('ball3', (.86, 1.10, .46), (-.55, 0, 1.66), gold); [B('box', (.94, .06, .16), (-.55, q * .60, 1.74), body) for q in (-1, 1)]; [B('box', (.06, 1.22, .16), (-.55 + q * .46, 0, 1.74), body) for q in (-1, 1)]
        B('box', (.66, .92, .24), (.42, 0, 1.36), white); B('box', (.60, .84, .46), (.42, 0, 1.68), glass); [B('box', (.07, .07, .50), (.42 + a * .29, q * .41, 1.68), white) for a in (-1, 1) for q in (-1, 1)]; B('box', (.80, 1.04, .11), (.40, 0, 1.96), white)
        [B('box', (.07, .15, .08), (.80, q, 1.97), lamp) for q in (-.36, -.12, .12, .36)]; [B('cyl16', (.24, .24, .07), (.42 + .33, q * .33, 1.36), lamp, (0, pi / 2, 0)) for q in (-1, 1)]
        B('cyl12', (.11, .11, .62), (-.12, -.50, 1.78), steel); B('cyl12', (.15, .15, .10), (-.12, -.50, 2.10), dark); B('ball2', (.11, .11, .11), (.10, .36, 2.05), beacon); B('box', (.70, .46, .34), (.92, 0, .72), navy, (0, .42, 0))
        for q in (-1, 1): B('box', (.95, .07, .09), (1.15, q * .62, .92), steel, (0, .12, 0)); B('box', (.30, .10, .07), (-1.52, q * .42, .74), coral)
        if k >= 1:                                                                         # combine: chute, ladder, rails
            B('cyl16', (.20, .20, 1.15), (-1.02, .42, 1.98), body, (0, -.9, 0)); B('cyl16', (.23, .23, .12), (-1.45, .42, 2.32), coral, (0, -.9, 0)); [B('box', (.05, .22, .03), (.10, .72, .55 + i * .13), steel) for i in range(6)]; [B('box', (.03, .03, .80), (.10, .72 + q * .11, .86), steel) for q in (-1, 1)]
            [B('box', (1.0, .025, .03), (-.45, q * .69, 1.34 + h), white) for q in (-1, 1) for h in (.10, .20)]; [B('box', (.03, .03, .24), (-.95 + i * .25, q * .69, 1.45), white) for q in (-1, 1) for i in range(5)]
        if k >= 2:                                                                         # monster: side tanks, second stack, lamps, hazard stripes
            for q in (-1, 1):
                B('cyl20', (.34, .34, 1.20), (-.35, q * .82, 1.06), white, (0, pi / 2, 0)); [B('cyl20', (.355, .355, .05), (-.35 + a, q * .82, 1.06), coral, (0, pi / 2, 0)) for a in (-.4, 0, .4)]; B('cyl12', (.10, .10, .80), (-.95, q * .40, 1.80), steel); B('cyl12', (.14, .14, .12), (-.95, q * .40, 2.22), dark); B('cyl16', (.17, .17, 1.0), (-1.15, q * .62, 1.95), body, (0, -.75, 0)); B('cyl16', (.21, .21, .10), (-1.50, q * .62, 2.32), coral, (0, -.75, 0))
            [B('box', (.03, .06, .05), (.765, -.42 + i * .07, 1.27), window) for i in range(13)]; [B('box', (.05, .10, .10), (-1.43, -.45 + i * .18, 1.18), yellow if i % 2 else dark) for i in range(6)]; [B('box', (.10, .015, .06), (-.95 + i * .16, q * .655, 1.20), window) for i in range(8) for q in (-1, 1)]
        if k >= 3: M.tower(B)
        W = W0                                                                             # header: trough, side plates, dividers; it can lift
        U = lambda *a: B(*a, to=H); U('box', (.09, W, .52), (-.46, 0, .52), coral); U('box', (.55, W, .06), (-.22, 0, .17), navy); U('box', (.12, W, .07), (-.44, 0, .82), white); U('cyl16', (.22, .22, W * .97), (-.24, 0, .36), steel, (pi / 2, 0, 0))
        [U('box', (.95, .05, .50), (-.05, q * W / 2, .44), coral) for q in (-1, 1)]; [U('cone8', (.12, .12, .55), (.45, q * W / 2, .22), white, (0, pi / 2, 0)) for q in (-1, 1)]; [U('box', (.80, .05, .07), (-.12, q * W * .47, .88), navy, (0, .1, 0)) for q in (-1, 1)]
        if k >= 1: [U('box', (.012, .10, .10), (-.51, -W / 2 + .15 + i * .2, .52), yellow if i % 2 else dark) for i in range(14)]
        if k >= 2: [U('box', (.05, .09, .07), (-.40, -W / 2 + W * (i + .5) / 12, .90), lamp) for i in range(12)]
        if k >= 3: [U('box', (.02, .035, .03), (-.405, -W / 2 + W * (i + .5) / 60, .60 + .06 * (i % 2)), window) for i in range(60)]; [U('box', (.03, .03, .55), (-.50, -W / 2 + W * (i + .5) / 16, .52), navy) for i in range(16)]
        M.head = obj(name + '_header', mesh(name + '_header', H, b * .5, 2 if k < 3 else 1), (FRONT * s, 0, 0), col='PLAYBACK'); M.head.parent = M.root; r = M.rr = .50; Q = []; V = lambda *a: B(*a, to=Q); bats = 6
        for i in range(bats):
            a = 2 * pi * i / bats; c, d = math.cos(a), math.sin(a); V('box', (.05, W * .955, .13), (c * r, 0, d * r), coral, (0, -a, 0)); nt = (12, 18, 30, 44)[k]; [V('box', (.022, .022, .17), (c * r - d * .04, -W * .46 + W * .92 * j / (nt - 1), d * r - .11), yellow if k == 3 else white) for j in range(nt)]
            [V('box', (r, .05, .06), (c * r / 2, y, d * r / 2), white, (0, -a, 0)) for y in np.linspace(-W * .465, W * .465, (2, 3, 4, 6)[k])]
        V('cyl12', (.10, .10, W * .97), (0, 0, 0), steel, (pi / 2, 0, 0)); M.reel = obj(name + '_reel', mesh(name + '_reel', Q, 0), (.12 * s, 0, .74 * s), col='PLAYBACK'); M.reel.parent = M.head; M.reel.rotation_mode = 'XYZ'
        o = obj(name + '_body', mesh(name + '_body', P, b, 2 if k < 3 else 1), col='PLAYBACK'); o.parent = M.root; M.parts = [M.head, M.reel, o]
        for x, y, r, w in {0: [(.40, .74, .46, .34), (-.95, .62, .31, .26)], 1: [(.40, .76, .48, .36), (-.95, .64, .33, .28)], 2: [(.52, .82, .40, .30), (-.36, .82, .40, .30), (-1.12, .74, .34, .28)], 3: [(.50, .86, .42, .24), (-.40, .86, .42, .24), (-1.15, .84, .40, .24)]}[k]:
            me = wheel(f'{name}_wheel_{x}', r * s, w * s, k)
            for q in (-1, 1): o = obj(name + '_wheel', me, (x * s, q * y * s, r * s), col='PLAYBACK'); o.parent = M.root; o.rotation_mode = 'XYZ'; o['r'] = r * s; M.parts.append(o)
        M.wheels = M.parts[3:]
    def tower(M, B):
        """the titan: a ship's bridge on a harvester, windows for scale, a readable underside"""
        T = .92                                                                            # the bridge stands on a tower of engine decks
        B('box', (.95, 1.16, .62), (-.52, 0, 2.02), blue); B('box', (1.00, 1.22, .08), (-.52, 0, 2.34), white); B('box', (.80, .98, .42), (-.52, 0, 2.58), navy); B('box', (.84, 1.02, .06), (-.52, 0, 2.80), coral); [B('box', (.05, .10, .40), (-.06, -.45 + i * .18, 1.98), steel) for i in range(6)]; [B('box', (.012, .045, .055), (-.115, -.42 + i * .084, 2.62), window) for i in range(11)]; [B('box', (.012, .045, .055), (-.115, -.42 + i * .084, 2.50), window) for i in range(11)]
        B('box', (.70, .86, .22), (-.55, 0, 2.02 + T), white); B('box', (.50, .74, .20), (-.48, 0, 2.21 + T), glass); B('box', (.62, .96, .09), (-.44, 0, 2.36 + T), white); B('box', (.44, .60, .16), (-.48, 0, 2.47 + T), blue); B('box', (.03, .54, .07), (-.25, 0, 2.47 + T), window); B('box', (.52, .70, .04), (-.46, 0, 2.57 + T), white); B('cyl8', (.02, .02, .42), (-.55, .2, 2.78 + T), steel); B('cyl8', (.02, .02, .30), (-.50, -.2, 2.72 + T), steel); B('ball2', (.05, .05, .05), (-.55, .2, 3.0 + T), beacon); [B('box', (.05, .11, .08), (-.12, -.36 + i * .18, 2.37 + T), lamp) for i in range(5)]
        for q in (-1, 1):                                                                  # shoulders with engine rooms and four big stacks
            B('box', (1.15, .52, 1.20), (-.42, q * 1.06, 1.80), blue); B('box', (1.20, .56, .10), (-.42, q * 1.06, 1.30), white); B('box', (1.20, .56, .07), (-.42, q * 1.06, 2.12), white); B('box', (1.0, .42, .20), (-.42, q * 1.06, 2.48), navy); B('box', (.05, .40, .34), (.17, q * 1.06, 1.88), dark); [B('box', (.06, .38, .025), (.18, q * 1.06, 1.76 + i * .08), steel) for i in range(4)]
            [B('box', (.012, .038, .045), (.165, q * (.85 + i * .07), h), window) for i in range(7) for h in (2.24, 2.34)]; [B('cyl16', (.20, .20, 1.25), (-.26 - a, q * (.96 + a * .4), 3.05), white if a else coral) for a in (0, .46)]; [B('cyl16', (.206, .206, .16), (-.26 - a, q * (.96 + a * .4), 3.40), coral if a else white) for a in (0, .46)]; [B('cyl16', (.23, .23, .12), (-.26 - a, q * (.96 + a * .4), 3.70), dark) for a in (0, .46)]; [B('box', (.10, .70, .12), (.02, q * .75, h), steel) for h in (1.5, 2.0)]; [B('cyl16', (.17, .17, .06), (.18, q * y, 1.52), lamp, (0, pi / 2, 0)) for y in (.93, 1.19)]
        for i in range(17): [B('box', (.012, .028, .034), (.752 if h < 1.4 else -.195, -.52 + i * .065, h), window) for h in (1.31, 1.40)]
        for q in (-1, 1):
            for i in range(20): [B('box', (.03, .012, .030), (-1.05 + i * .068, q * .655, h), window) for h in (1.16, 1.25)]
            [B('box', (.05, .16, .11), (.80, q * (.18 + a * .22), 1.36), lamp) for a in (0, 1)]
            [B('box', (.05, .05, .56), (-1.05 + i * .26, q * .67, 1.06), navy) for i in range(6)]; B('box', (1.9, .03, .03), (-.30, q * .71, 1.42), white); [B('box', (.012, .012, .10), (-1.2 + i * .075, q * .71, 1.38), white) for i in range(25)]
        for i in range(9): B('box', (.05, 1.25, .07), (-1.35 + i * .27, 0, .50), steel)      # underside: beams, pipes, lamps
        for q in (-.30, -.18, .18, .30): B('cyl12', (.055, .055, 2.5), (-.25, q, .47), coral if abs(q) < .2 else white, (0, pi / 2, 0))
        for i in range(8): [B('box', (.07, .05, .025), (-1.2 + i * .27, q * .44, .49), lamp) for q in (-1, 1)]
        B('box', (.40, .56, .16), (-1.10, 0, .48), yellow); B('box', (.32, .48, .18), (-1.10, 0, .47), dark); [B('box', (.06, .10, .02), (-1.2 + i * .1, q * .33, .40), dark) for i in range(4) for q in (-1, 1)]
    def show(M, f0, f1):
        for o in M.parts:
            if f0 > 1: key(o, 'hide_render', 1, True)
            key(o, 'hide_render', max(f0, 1), False)
            if f1 <= N: key(o, 'hide_render', f1, True)
    def animate(M, fs, size, shake, turn, lift=None):
        s = M.s; r = np.random.default_rng(M.k); ph = r.uniform(0, 6, 6)
        for f in fs:
            i = ix(f); x, y = XY[i] if M.k < 3 else (0, TY[i] + FRONT * s); h = HD[i] if M.k < 3 else -pi / 2; d = (DIST if M.k < 3 else -TY)[i]; a = shake(f); lean = float(np.clip((HD[min(i + 3, len(HD) - 1)] - HD[max(i - 3, 0)]) * 1.1, -.07, .07)) if M.k < 3 else 0; z = a * (math.sin(f * 1.9 + ph[0]) + .6 * math.sin(f * 2.9 + ph[1])) * .012 * s
            key(M.root, 'location', f, (x, y, abs(z) + (TZ[i] if M.k == 3 else M.hop(f)))); key(M.root, 'rotation_euler', f, (lean + a * .010 * math.sin(f * 1.3 + ph[2]), M.nose(f) + a * .012 * math.sin(f * 1.7 + ph[3]), h)); key(M.root, 'scale', f, (size(f),) * 3); key(M.reel, 'rotation_euler', f, (0, turn(f), 0)); key(M.head, 'location', f, (FRONT * s, 0, (lift(f) if lift else .02 * s * a * math.sin(f * .8)))) if lift or a else None
            for o in M.wheels: key(o, 'rotation_euler', f, (0, d / o['r'], 0))
        for o in (M.root, M.reel, M.head, *M.wheels): linear(o) if o.animation_data else None
    nose = hop = staticmethod(lambda f: 0)
pop = lambda f, f0, a=.36: 1 if f > f0 + 26 else a + (1 - a) * (1 - math.exp(-(f - f0) / 2.6) * math.cos((f - f0) * .62))
toy, monster, titan = Machine('toy_mower', 0), Machine('monster', 2), Machine('titan', 3); spin = lambda M: (lambda f: float(DIST[ix(f)]) / (.62 * M.s) + f * .03)
cough = lambda f: 0 if f < STALL - 6 else (3.2 if (f - STALL) % 13 < 5 else 1.0) if f < STALL + 30 else 2.5 + 5 * float(sm((f - STALL - 30) / 14)) if f < SHRINK else 0
toy.show(1, TAP); monster.show(TAP, SHRINK)
toy.nose = lambda f: .20 * math.exp(-(f - 786) / 5) * math.sin((f - 786) * .55) if f > 786 else -.13 * math.sin((f - LAST + 8) / 8 * pi) if LAST - 8 < f < LAST else 0
JOY = [(798, 12, .85), (810, 9, .42)]; hop = lambda f: sum(4 * h * (f - a) / n * (1 - (f - a) / n) for a, n, h in JOY if a <= f <= a + n)                       # two hops of joy after the last stalk
toy.hop = hop
toy.animate([*range(1, TAP + 1), *range(SHRINK, N + 1)], lambda f: 1 if f <= TAP else 1 + 1.6 * math.exp(-(f - SHRINK) / 4) * math.cos((f - SHRINK) * .55) if f < SHRINK + 40 else 1, lambda f: 1.1, spin(toy)); monster.nose = lambda f: .05 * math.exp(-(f - STALL - 14) / 9) * math.cos((f - STALL - 14) * .5) if f > STALL + 14 else 0
monster.animate(range(TAP, SHRINK + 1), lambda f: pop(f, TAP, .2) if f < STALL + 30 else 1 + .13 * float(sm((f - STALL - 30) / 15)) + .012 * math.sin(f * 2.2), lambda f: .7 + cough(f), spin(monster))
for o in toy.parts: key(o, 'hide_render', SHRINK, False); key(o, 'hide_render', LAST + 3, True); key(o, 'hide_render', 705, False)      # between the two the toy IS the comet and then the titan
T0F = GO; titan.show(T0F, 748); titan.nose = lambda f: float(np.interp(f, [GO, 518, SLAM - 2, SLAM], [-.10, -.09, -.02, .0])) if f < SLAM else .055 * math.exp(-(f - SLAM) / 8) * math.sin((f - SLAM) * .42 + .5); reel3 = lambda f: (f - T0F) * 2 * pi * 20 / 60 / 30; titan.animate(range(T0F, 749), lambda f: 1, lambda f: .22, reel3, lambda f: float(LIFT[ix(f)]))

# ---------------------------------------------------------------- wheat object
patch = .5 + .5 * np.sin(xy[:, 0] * .11 + 1.6 * np.sin(xy[:, 1] * .05)) * np.cos(xy[:, 1] * .083 + .7 * np.sin(xy[:, 0] * .07)); fine = .5 + .5 * np.sin(xy[:, 0] * .9 + 2 * np.sin(xy[:, 1] * .31)) * np.sin(xy[:, 1] * .7); lum = R.uniform(.80, 1.14, n) * (.90 + .2 * fine) * (1 - .15 * sm((xy[:, 1] - 18) / 40))
a, b, c = (np.array(S(h)) for h in ('#E08E1C', '#F6B62E', '#FFD75E')); col = np.ones((n, 4)); col[:, :3] = np.where(patch[:, None] < .5, a + (b - a) * patch[:, None] * 2, b + (c - b) * (patch[:, None] * 2 - 1)) * lum[:, None]
stripe = np.where(who == 3, np.floor((xy[:, 0] + HALF) / (2 * HALF / 10)) % 2, np.where(np.sin(face) > .3, .85, np.where(np.sin(face) < -.3, .1, .5))); s0, s1 = np.array(S('#C98436')), np.array(S('#F7C868')); cs = np.ones((n, 4)); cs[:, :3] = (s0 + (s1 - s0) * stripe[:, None]) * R.uniform(.78, 1.12, (n, 1))
lane = (who == 3) & (abs(abs(xy[:, 0]) - .86 * 27) < 3.1); cs[lane, :3] *= .62; high = .86 + .30 * R.random(n) + .16 * patch
def straw_mat(name, source, root, height, glow):
    m = grad = mat(name, rough=.75); t = m.node_tree; g = G(t); b = t.nodes['Principled BSDF']; c = g('ShaderNodeAttribute', attribute_type='INSTANCER', attribute_name=source, out='Color'); wv = g('ShaderNodeAttribute', attribute_type='INSTANCER', attribute_name='wv', out='Fac'); z = g('ShaderNodeSeparateXYZ', g('ShaderNodeTexCoord', out='Object'), out=2); up = mr(g, z, .05, height); c = g('ShaderNodeMix', data_type='RGBA', blend_type='MULTIPLY', ins={0: 1.0, 6: c, 7: g('ShaderNodeCombineColor', g.m('ADD', 1.0, wv), g.m('ADD', 1.0, wv), g.m('ADD', 1.0, g.m('MULTIPLY', wv, 1.3)))}, out=2); c = mixc(g, up, g('ShaderNodeMix', data_type='RGBA', blend_type='MULTIPLY', ins={0: 1.0, 6: c, 7: root}, out=2), c)
    t.links.new(c, b.inputs['Base Color']); t.links.new(c, b.inputs['Emission Color']); t.links.new(g.m('MULTIPLY', g.m('POWER', up, 1.6), keyed(t, [(1, glow), (STALL, glow * .95), (CLEAR, glow * .8), (N, glow * .4)], 'light shining through')), b.inputs['Emission Strength']); return m
ear, stub = straw_mat('wheat', 'col', (.34, .17, .07, 1), .95, .50), straw_mat('stubble', 'cs', (.70, .55, .42, 1), .20, .34); whole = []
for j in range(5):
    q = np.random.default_rng(j); P = []
    for i in range(6): r, w = .06 + .15 * (i > 0) * q.uniform(.6, 1.2), i * 2.2 + j; x, y = r * math.cos(w), r * math.sin(w); h = q.uniform(.84, 1.12); tx, ty = .20 * math.cos(w) + q.normal() * .05, .20 * math.sin(w) + q.normal() * .05; P += [('cone3', (.045, .045, h * 1.25), (x, y, h * .62), ear, (-ty * .4, tx * .4, 0)), ('cone5', (.15, .15, .44), (x + tx * .55, y + ty * .55, h + .20), ear, (-ty, tx, 0)), ('cone5', (.15, .15, .15), (x + tx * .45, y + ty * .45, h - .09), ear, (pi - ty, tx, 0))]
    whole.append(mesh(f'wheat_{j}', P))
for j in range(4):                                                                         # close to the lens: thinner stalks, ears made of three rows of grains and a beard
    q = np.random.default_rng(j + 20); P = []
    for i in range(6):
        r, w = .06 + .15 * (i > 0) * q.uniform(.6, 1.2), i * 2.2 + j; h = q.uniform(.84, 1.12); tx, ty = .20 * math.cos(w) + q.normal() * .05, .20 * math.sin(w) + q.normal() * .05; x, y = r * math.cos(w), r * math.sin(w); P.append(('cone4', (.036, .036, h * 1.3), (x, y, h * .62), ear, (-ty * .4, tx * .4, 0)))
        for a in range(4): P.append(('cone6', (.135 - .018 * a, .135 - .018 * a, .24), (x + tx * (.42 + a * .10), y + ty * (.42 + a * .10), h - .06 + a * .115), ear, (-ty * 1.2, tx * 1.2, a * .5)))
        P += [('cone3', (.014, .014, .34), (x + tx * .9 + .05 * math.cos(b), y + ty * .9 + .05 * math.sin(b), h + .46), ear, (-ty * 1.4 - .16 * math.sin(b), tx * 1.4 + .16 * math.cos(b), 0)) for b in (0, 2.1, 4.2)]; P.append(('box', (.26, .02, .045), (x + .10 * math.cos(w * 2), y + .10 * math.sin(w * 2), h * .5), ear, (0, -.9, w * 2)))
    whole.append(mesh(f'wheat_near_{j}', P))
short = mesh('stubble', [('cone4', (.09, .09, .34), (.13 * math.cos(i * 2.4) * (i > 0), .13 * math.sin(i * 2.4) * (i > 0), .15), stub, (.2 * math.sin(i), .2 * math.cos(i * 2), 0)) for i in range(5)])
def lead(f):
    """what bends the stalks at frame f: position, heading, half width, reach, strength"""
    if SLAM <= f < 700: return (0, TY[ix(f)], -pi / 2, HALF, 34., .62)
    if SHRINK <= f < 706: return (*stop, 0, 1, .1, 0)
    i = ix(f); s = 1 if f < TAP else 9 if f < SHRINK else 1; h = HD[i]; return (XY[i][0] + math.cos(h) * FRONT * s, XY[i][1] + math.sin(h) * FRONT * s, h, W0 * s / 2, 1.0 + .62 * s, .95 if s < 9 else .8)
bend = obj('bender', None, col='PLAYBACK')
for f in range(1, N + 1): x, y, h, w, r, k = lead(f); key(bend, 'location', f, (x, y, 0)); key(bend, 'rotation_euler', f, (0, 0, h)); key(bend, 'scale', f, (w, r, k))      # scale carries width, reach and strength
linear(bend)
o, g, gi, done = gn_object('WHEAT_FIELD', points('wheat_points', np.c_[xy, 0 * xy[:, 0]], col=col, cs=cs, tcut=tc, rnd=R.random(n), high=high, near=(((xy[:, 1] < 26) & (abs(xy[:, 0]) < 22)) | ((xy[:, 1] > 118) & (abs(xy[:, 0] - LANE - 2) < 9))).astype(int)), 'PLAYBACK'); geo = g('GeometryNodeSetID', gi); tm = g('GeometryNodeInputSceneTime', out=None); fr, sec = tm.outputs['Frame'], tm.outputs['Seconds']; pos, rnd = g('GeometryNodeInputPosition'), attr(g, 'rnd'); gone = g('FunctionNodeCompare', fr, attr(g, 'tcut'), operation='GREATER_EQUAL')
info = g('GeometryNodeObjectInfo', bend, out=None, transform_space='ORIGINAL'); hw, reach, power = g('ShaderNodeSeparateXYZ', info.outputs['Scale'], out=None).outputs[:3]; rel = g('FunctionNodeRotateVector', g.vm('SUBTRACT', pos, info.outputs['Location']), g('FunctionNodeInvertRotation', info.outputs['Rotation'])); u, v, _ = g('ShaderNodeSeparateXYZ', rel, out=None).outputs[:3]; side = g.m('MULTIPLY', g.m('SIGN', v), g.m('MAXIMUM', g.m('SUBTRACT', g.m('ABSOLUTE', v), hw), 0.0)); off = g('ShaderNodeCombineXYZ', g.m('MAXIMUM', u, 0.0), side, 0.0); near = g.m('MULTIPLY', g.m('MULTIPLY', g.m('POWER', g.m('MAXIMUM', g.m('SUBTRACT', 1.0, g.m('DIVIDE', g.vm('LENGTH', off, out='Value'), reach)), 0.0), 1.6), power), g.m('GREATER_THAN', u, g.m('MULTIPLY', reach, -1.0)))
away = g('FunctionNodeRotateVector', g.vm('NORMALIZE', g.vm('ADD', off, (.02, 0, 0))), info.outputs['Rotation']); px, py, _ = g('ShaderNodeSeparateXYZ', pos, out=None).outputs[:3]; wave = g.m('SINE', g.m('SUBTRACT', g.m('ADD', g.m('MULTIPLY', px, .17), g.m('MULTIPLY', py, .11)), g.m('MULTIPLY', sec, 2.3))); wave2 = g.m('SINE', g.m('SUBTRACT', g.m('ADD', g.m('MULTIPLY', px, -.31), g.m('MULTIPLY', py, .23)), g.m('MULTIPLY', sec, 3.1))); wv = g.m('ADD', g.m('MULTIPLY', wave, .6), g.m('MULTIPLY', g.m('MULTIPLY', wave2, wave), .4)); flutter = g.m('MULTIPLY', g.m('SINE', g.m('ADD', g.m('MULTIPLY', sec, 7.0), g.m('MULTIPLY', rnd, 6.28))), g.m('ADD', .05, g.m('MULTIPLY', near, .10)))
bell = lambda v, w: g.m('EXPONENT', g.m('MULTIPLY', g.m('MULTIPLY', g.m('DIVIDE', v, w), g.m('DIVIDE', v, w)), -1.0))
along = g.m('ADD', g.m('MULTIPLY', px, .32), g.m('MULTIPLY', py, .95)); run = g.m('SUBTRACT', along, g.m('MULTIPLY', g.m('SUBTRACT', fr, 56.0), 1.25)); calm = g.m('MULTIPLY', mr(g, fr, 48., 62.), mr(g, fr, 128., 108.)); gust = g.m('MULTIPLY', g.m('ADD', bell(run, 5.0), g.m('MULTIPLY', bell(g.m('ADD', run, 27.0), 4.0), .85)), calm)      # two clear gusts overtake the toy
cx_, cy_ = g.m('SUBTRACT', px, g.m('SUBTRACT', g.m('MULTIPLY', fr, .5), 34.0)), g.m('SUBTRACT', py, g.m('ADD', 62.0, g.m('MULTIPLY', g.m('SINE', g.m('MULTIPLY', px, .19)), 4.0))); cloud = mr(g, g.m('SQRT', g.m('ADD', g.m('MULTIPLY', g.m('DIVIDE', cx_, 30.0), g.m('DIVIDE', cx_, 30.0)), g.m('MULTIPLY', g.m('DIVIDE', cy_, 17.0), g.m('DIVIDE', cy_, 17.0)))), 1.15, .72)
hub = g.vm('SUBTRACT', pos, (0, HUB, 0)); ring = g.m('MULTIPLY', bell(g.m('SUBTRACT', g.vm('LENGTH', hub, out='Value'), g.m('MULTIPLY', g.m('SUBTRACT', fr, float(SLAM - 1)), RING)), 7.5), g.m('GREATER_THAN', fr, SLAM - .5))      # the slam of the titan runs through the whole field
lean = g.vm('ADD', g.vm('ADD', vs(g, away, near), g.vm('ADD', vs(g, (.32, .95, 0), g.m('MULTIPLY', gust, .55)), vs(g, g.vm('NORMALIZE', hub), g.m('MULTIPLY', ring, 1.05)))), vs(g, (.8, -.45, 0), g.m('ADD', g.m('ADD', .07, g.m('MULTIPLY', wv, .15)), flutter))); tilt = g('FunctionNodeAxisAngleToRotation', g.vm('CROSS_PRODUCT', (0, 0, 1), lean), g.vm('LENGTH', lean, out='Value')); yaw = g('FunctionNodeAxisAngleToRotation', (0, 0, 1), g.m('MULTIPLY', rnd, 6.28)); rot = g('GeometryNodeSwitch', gone, g('FunctionNodeRotateRotation', yaw, ins={'Rotate By': tilt}, rotation_space='GLOBAL'), yaw, input_type='ROTATION')
geo = g('GeometryNodeStoreNamedAttribute', geo, ins={'Name': 'wv', 'Value': g.m('ADD', g('GeometryNodeSwitch', gone, g.m('ADD', g.m('ADD', g.m('MULTIPLY', wv, .17), g.m('MULTIPLY', gust, .26)), g.m('MULTIPLY', ring, .85)), g.m('MULTIPLY', ring, .40), input_type='FLOAT'), g.m('MULTIPLY', cloud, -.27))}); idx = g('GeometryNodeSwitch', gone, g('FunctionNodeFloatToInt', g('GeometryNodeSwitch', attr(g, 'near', 'INT'), g.m('MULTIPLY', rnd, 4.999), g.m('ADD', 5.0, g.m('MULTIPLY', rnd, 3.999)), input_type='FLOAT'), rounding_mode='FLOOR'), 9, input_type='INT'); size = attr(g, 'high'); wide = 1.35 if DRAFT else 1.0
done(g('GeometryNodeInstanceOnPoints', geo, ins={'Instance': variants(g, [*whole, short], 'clump'), 'Pick Instance': True, 'Instance Index': idx, 'Rotation': rot, 'Scale': g('ShaderNodeCombineXYZ', g.m('MULTIPLY', size, wide), g.m('MULTIPLY', size, wide), size)}))

# ---------------------------------------------------------------- flying straw, closed form
class Chips:
    """each piece: birth frame, start, speed, drag, size, colour; flight, landing and lying still are one formula"""
    def __init__(s): s.e = []
    def emit(s, f, p, v, size, col, drag=1.1, g=9.8, rest=1.2, floor=.06):
        k = len(f); s.e.append([np.broadcast_to(np.asarray(q, 'f4'), (k, *w)).copy() for q, w in ((f, ()), (p, (3,)), (v, (3,)), (size, ()), (col, (4,)), (drag, ()), (g, ()), (rest, ()), (floor, ()))])
    def build(s, name, me, cams=()):
        f, p, v, size, col, k, gr, rest, fl = (np.concatenate(q) for q in zip(*s.e)); keep = np.ones(len(f), bool)
        for t in np.arange(0, 6, .07):                                                      # pieces that would hit a lens never start
            h = (1 - np.exp(-k * t)) / k; q = np.stack([p[:, 0] + v[:, 0] * h, p[:, 1] + v[:, 1] * h, np.maximum(p[:, 2] + (v[:, 2] + gr / k) * h - gr * t / k, 0)], 1); i = np.clip((f + t * FPS).astype(int), 1, N) - 1
            for P in cams: keep &= np.linalg.norm(q - P[i], axis=1) > np.interp(i, [0, TAP - 8, TAP + 14, SHRINK - 2, SHRINK + 5, GO], [2.6, 3.5, 26, 26, 7, 9])
        LOG['straw_kept_off_the_lens'] = int((~keep).sum()); f, p, v, size, col, k, gr, rest, fl = (q[keep] for q in (f, p, v, size, col, k, gr, rest, fl)); m = len(f); lo, hi = np.zeros(m), np.full(m, 9.)
        z = lambda t: p[:, 2] + (v[:, 2] + gr / k) * (1 - np.exp(-k * t)) / k - gr * t / k
        for _ in range(26): t = (lo + hi) / 2; up = z(t) > fl; lo = np.where(up, t, lo); hi = np.where(up, hi, t)
        o, g, gi, done = gn_object(name, points(name + '_points', p, col=col, t0=f, vel=v, k=k, gr=gr, tl=lo.astype('f4'), life=np.minimum(lo + rest, np.where(p[:, 2] > 40, .9 + np.modf(f * 7.3)[0], np.where((p[:, 2] > 12) & (f < SHRINK), np.maximum((SHRINK - 6 + 20 * np.modf(f * 7.3)[0] - f) / FPS, .1), 9))).astype('f4'), size=size, ax=np.random.default_rng(3).normal(size=(m, 3)), sp=5 + 10 * np.abs(np.modf(f * 3.7)[0])), 'FX'); geo = g('GeometryNodeSetID', gi); age = g.m('DIVIDE', g.m('SUBTRACT', g('GeometryNodeInputSceneTime', out='Frame'), attr(g, 't0')), 30.0); t = g.m('MINIMUM', g.m('MAXIMUM', age, 0.0), attr(g, 'tl')); K, gg = attr(g, 'k'), attr(g, 'gr'); e = g.m('DIVIDE', g.m('SUBTRACT', 1.0, g.m('EXPONENT', g.m('MULTIPLY', g.m('MULTIPLY', K, t), -1.0))), K); w = g.m('DIVIDE', gg, K)
        offs = g.vm('ADD', vs(g, attr(g, 'vel', 'FLOAT_VECTOR'), e), g('ShaderNodeCombineXYZ', 0.0, 0.0, g.m('MULTIPLY', w, g.m('SUBTRACT', e, t)))); alive = g.m('MULTIPLY', g('FunctionNodeCompare', age, 0.0, operation='GREATER_EQUAL'), g('FunctionNodeCompare', age, attr(g, 'life'), operation='LESS_THAN')); q = g.m('MULTIPLY', attr(g, 'size'), g('ShaderNodeMapRange', g.m('SUBTRACT', attr(g, 'life'), age), 0.0, .25)); pr = obj('proto_' + name, me, col='PROTOTYPES')
        done(g('GeometryNodeInstanceOnPoints', g('GeometryNodeSetPosition', geo, ins={'Offset': offs}), ins={'Selection': alive, 'Instance': g('GeometryNodeObjectInfo', pr, out='Geometry'), 'Rotation': g('FunctionNodeAxisAngleToRotation', attr(g, 'ax', 'FLOAT_VECTOR'), g.m('MULTIPLY', t, attr(g, 'sp'))), 'Scale': g('ShaderNodeCombineXYZ', q, q, q)})); LOG['flying_straw'] = m; return o
chips = Chips(); SC = np.array([(*S(h), 1) for h in ('#FFD257', '#F2B632', '#FFE28A', '#D88A1E')])
def world_dir(f, v): h = HD[ix(f)]; c, s = math.cos(h), math.sin(h); return np.stack([v[:, 0] * c - v[:, 1] * s, v[:, 0] * s + v[:, 1] * c, v[:, 2]], 1)
for k, rate, sz, up in ((0, 1.8, .30, (1.4, 4.4)), (2, .75, 1.15, (10, 23)), (3, .42, 1.8, (10, 42))):      # thrown up where the reel strikes
    c = np.where((who == k) & (tc > -30))[0]; c = np.repeat(c, int(np.ceil(rate))); c = c[R.random(len(c)) < rate / np.ceil(rate) * (1 if k < 3 else np.interp(xy[c, 1], [0, 25, 60], [.22, .4, 1]))]; q = len(c); h = face[c] if k < 3 else np.full(q, -pi / 2); sp = np.interp(tc[c], F, np.gradient(DIST if k < 3 else -TY) * FPS); fw = sp * (R.uniform(.35, 1.15, q) if k < 3 else R.uniform(.75, 1.75, q)); sd = R.normal(0, .9 + .7 * k, q); chips.emit(tc[c] + R.uniform(0, 2, q), np.c_[xy[c], R.uniform(.3, 1.0, q) + (k == 3) * R.uniform(0, 5, q)], np.c_[np.cos(h) * fw - np.sin(h) * sd, np.sin(h) * fw + np.cos(h) * sd, R.uniform(*up, q) * (1 if k < 3 else np.interp(xy[c, 1], [15, 60], [.3, 1]))], sz * R.uniform(.6, 1.3, q) * (1 if k < 3 else np.interp(xy[c, 1], [15, 70], [.36, 1])), SC[R.integers(0, 4, q)], .9 if k < 3 else .55, (9.8, 13, 17, 26)[k])
c = np.where(who == 4)[0]; c = np.repeat(c, 3); q = len(c); chips.emit(tc[c], np.c_[xy[c], R.uniform(.4, 1.1, q)], np.c_[R.normal(-.6, 1.6, q), R.normal(-.8, 1.4, q), R.uniform(3, 7.5, q)], .34 * R.uniform(.7, 1.2, q), SC[R.integers(0, 4, q)], .9)
def stream(M, f0, f1, per, local, vel, spread, sz, drag=.8):
    """straw leaving a chute; `local` and `vel` in the frame of the machine"""
    for f in range(f0, f1):
        i = ix(f); s = M.s; q = per; p = np.array(local) * s + R.normal(0, .05 * s, (q, 3)); v = np.array(vel) + R.normal(0, spread, (q, 3)); fly = f + R.uniform(0, 1, q)
        if M.k < 3: chips.emit(fly, np.c_[world_dir(f, p)[:, :2] + XY[i], p[:, 2]], world_dir(f, v) + np.r_[(XY[i] - XY[i - 1]) * FPS, 0] * .85, sz * R.uniform(.6, 1.25, q), SC[R.integers(0, 4, q)], drag)
        else: chips.emit(fly, np.c_[p[:, 1], TY[i] + FRONT * s - p[:, 0], p[:, 2] + TZ[i]], np.c_[v[:, 1], -v[:, 0] - 26, v[:, 2]], sz * R.uniform(.6, 1.25, q), SC[R.integers(0, 4, q)], drag)
stream(toy, -20, TAP, 3, (-1.3, 0, 1.2), (-2.5, 0, 4.2), .8, .30)
for q in (-1, 1): stream(monster, TAP + 5, STALL + 6, 48, (-1.52, q * .62, 2.36), (-11, q * 8, 19), 2.1, .95); stream(titan, SLAM - 3, 700, 34, (-.26, q * .96, 3.75), (-4, q * 11, 30), 5, 2.4)
q = 760; a_ = R.uniform(0, 2 * pi, q); v_ = R.uniform(18, 46, q); chips.emit(np.full(q, SHRINK - 1.) + R.uniform(0, 1.5, q), np.c_[stop[0] + np.cos(a_) * R.uniform(1, 6, q), stop[1] + np.sin(a_) * R.uniform(1, 6, q), R.uniform(1, 6, q)], np.c_[np.cos(a_) * v_, np.sin(a_) * v_, R.uniform(4, 13, q)], 1.0 * R.uniform(.6, 1.2, q), SC[R.integers(0, 4, q)], 1.0, 26., .12)      # ring of straw when the boiler bursts
straw = mat('straw_chip', attr=True, rough=.7, glow=.30)

# ---------------------------------------------------------------- bales: real rigid bodies, let go by the machines
hay = mat('bale', attr=True, rough=.9, glow=.10); t = hay.node_tree; g = G(t); b = t.nodes['Principled BSDF']; co = g('ShaderNodeSeparateXYZ', g('ShaderNodeTexCoord', out='Object'), out=None).outputs; rad = g('ShaderNodeVectorMath', g('ShaderNodeCombineXYZ', co[0], co[1], 0.0), operation='LENGTH', out='Value'); ring = g.m('MULTIPLY', g.m('ADD', g.m('SINE', g.m('MULTIPLY', rad, 52.0)), 1.0), .16); c = b.inputs['Base Color'].links[0].from_socket; strip = g.m('MULTIPLY', g.m('GREATER_THAN', g.m('SINE', g.m('MULTIPLY', co[2], 15.0)), .9), .35); t.links.new(mixc(g, g.m('ADD', ring, strip), c, c4('#8A4F1C')), b.inputs['Base Color'])
bale = mesh('bale', [('cyl24', (2, 2, 1.7), (0, 0, 0), hay)]); bm = bmesh.new(); bm.from_mesh(bale); bmesh.ops.bevel(bm, geom=[e for e in bm.edges if e.calc_face_angle(0) > 1.2], offset=.12, segments=2, affect='EDGES', profile=.5); bm.to_mesh(bale); bm.free(); BL = []      # frame, x, y, z, size, speed xyz, turn
for M, f0, f1, gap, z in ((monster, TAP + 20, STALL, 11, 1.35),):
    for f in range(f0, f1, gap):
        i = ix(f); h = HD[i]; v = (XY[i] - XY[i - 1]) * FPS
        for q in (-1, 1): p = XY[i] + np.array([math.cos(h), math.sin(h)]) * -1.75 * M.s + np.array([-math.sin(h), math.cos(h)]) * q * .42 * M.s; BL.append((f, *p, .62 * M.s, z, *(v * .35), 1.5, h))
yb = 163.
while yb > 2:
    f = float(np.interp(-(yb - 2.7 * 27), -TY[::1], F)); f = float(F[np.argmax(TY < yb - 2.85 * 27)])
    for j in range(16):
        x = -35.6 + j * 4.75 + R.normal(0, .06)
        if (yb < 19 and -12.5 < x < 9.5) or f > 742: continue
        BL.append((f + abs(j - 7.5) * .3 + R.uniform(0, 1), x, yb + R.normal(0, .06), R.uniform(9.6, 10.6), 1.18, R.normal(0, .12), -1.2 + R.normal(0, .3), -3, -pi / 2))
    yb -= 4.3
nb = len(BL); LOG['bales'] = nb; tag = hashlib.md5(json.dumps([[round(float(v), 3) for v in q] for q in BL]).encode()).hexdigest()[:10]; cache = f'{OUT}/bales-{tag}.npz'
if os.path.exists(cache) and not os.environ.get('RESIM'): z = np.load(cache); BP, BQ = z['P'], z['Q']
else:
    RS = np.random.default_rng(2); K = Bullet(8, 10, -26); hidden = {z: mesh(f'hull{z}', [('cyl16', (2 * z, 2 * z, 1.7 * z), (0, 0, 0), hay)]) for z in {q[4] for q in BL}}
    for i, q in enumerate(BL): K.add(hidden[q[4]], (q[1], q[2], q[3]), qmul(qaxis((0, 0, 1), q[8] + RS.normal(0, .08)), qaxis((1, 0, 0), pi / 2 + RS.normal(0, .06))), 1, 'CYLINDER', use_start_deactivated=False)
    slab = mesh('slab', [('box', (400, 500, 4), (0, 0, 0), hay)]); K.static(slab, (0, 80, -2), friction=1.); K.setup(friction=.75, restitution=.30, linear_damping=.10, angular_damping=.88, deactivate_linear_velocity=.5, deactivate_angular_velocity=.6); due = {}
    for i, q in enumerate(BL): K.o[i].rigid_body.kinematic = True; due.setdefault(int(q[0]), []).append(i)
    def release(f, P, Q):
        for i in due.get(f + 1, ()): K.o[i].location = Vector(BL[i][1:4]) + Vector(BL[i][5:8]) / FPS          # one kinematic frame gives the speed ...
        for i in due.get(f, ()): K.o[i].rigid_body.kinematic = False                                          # ... then gravity takes over
    BP, BQ = K.run(release); K.clear(); np.savez_compressed(cache, P=BP, Q=BQ); BP, BQ = BP.copy(), BQ.copy()
LOG['bales_below_floor'] = int((BP[-1, :, 2] < .3).sum()); LOG['bale_top_speed'] = round(float(np.abs(np.diff(BP, axis=0)).max() * FPS), 1)
p = Pool('BALES', bale, nb); p.P[..., :3] = BP; p.Q[:] = BQ; land = []
for i, q in enumerate(BL):
    f = max(int(q[0]), 1); gsz = np.clip((np.arange(1, N + 1) - f + 1) / 4, 0, 1) if q[4] != 1.18 else (np.arange(1, N + 1) >= f) * 1.; p.P[:, i, 3] = q[4] * gsz; w = BP[:, i, 2]; hit = np.where((np.arange(N) > f) & (w < q[4] * 1.12))[0]; land.append((int(hit[0]) + 1 if len(hit) else N, float(BP[-1, i, 0]), float(BP[-1, i, 1]), q[4]))
stand = (abs(1 - 2 * (BQ[-1, :, 1] ** 2 + BQ[-1, :, 2] ** 2)) > .45) & (BP[-1, :, 1] < 48) & np.array([q[4] == 1.18 for q in BL]); p.P[:, stand, 3] = 0; LOG['upright_bales_removed'] = [[round(float(v), 1) for v in q[:2]] for q in BP[-1, stand]]; LOG['first_upright'] = int(min([BL[i][0] for i in np.where(stand)[0]], default=N))      # a bale on its end behind the scarecrow looks like a mistake
c = np.array([S('#F4BE4E'), S('#E8A838'), S('#FFD36B')])[R.integers(0, 3, nb)] * R.uniform(.88, 1.08, (nb, 1)); p.col[:, :3] = c; stable_ids(p.build())

# ---------------------------------------------------------------- scarecrow
burlap, shirt, trous, hatm, ink, wood = mat('burlap', S('#EBC48C'), .9, glow=.10), mat('shirt', S('#FFF0D8'), .9, glow=.06), mat('dungarees', S('#2F55C9'), .85), mat('hat', S('#F0BC4A'), .85, glow=.06), mat('ink', S('#3A2233'), .7), mat('wood', S('#8A5230'), .85); polem = mat('pole', S('#D6A765'), .8, glow=.10); tuftm = mat('stuffing', S('#FFCB4A'), .8, glow=.12)
def fringe(at_, axis, k=9, L=.34, r=.12):
    P = []
    for i in range(k): a = 2 * pi * i / k; q = Vector((math.cos(a), math.sin(a), 0)) * .45 + Vector((0, 0, 1)); e = (Vector(axis).to_track_quat('Z', 'Y') @ q).normalized(); P.append(('cone4', (.07, .07, L), tuple(Vector(at_) + e * L * .5 + (Vector(axis).to_track_quat('Z', 'Y') @ Vector((math.cos(a), math.sin(a), 0))) * r * .5), tuftm, tuple(e.to_track_quat('Z', 'Y').to_euler())))
    return P
crow = obj('scarecrow', None, (*SCARE, 0)); crow.rotation_mode = 'XYZ'; crow.rotation_euler = (0, 0, .10)
body = [('cyl10', (.24, .24, 2.7), (0, .05, 1.2), polem), ('ball3', (1.0, .8, .34), (0, .12, .03), tuftm), ('box', (.86, .52, .98), (0, 0, 2.12), shirt), ('box', (.90, .56, .52), (0, 0, 1.74), trous), ('box', (.46, .06, .46), (0, -.28, 2.12), trous), *[('box', (.09, .58, .60), (q * .27, 0, 2.38), trous) for q in (-1, 1)], *[('ball2', (.09, .05, .09), (q * .19, -.32, 2.28), tuftm) for q in (-1, 1)], ('box', (.22, .03, .22), (.24, -.29, 1.70), coral, (0, .12, 0)), ('cyl12', (.40, .40, .16), (0, 0, 2.62), coral), ('box', (.20, .07, .42), (.12, -.24, 2.42), coral, (0, .2, 0)), *fringe((-.2, 0, 1.46), (0, 0, -1)), *fringe((.2, 0, 1.46), (0, 0, -1)), *fringe((0, 0, 2.62), (0, -.2, 1), 8, .22, .3)]
trunk = obj('scarecrow_body', mesh('scarecrow_body', body, .06), col='SET'); trunk.parent = crow
face_ = [('ball4', (.86, .80, .84), (0, 0, 0), burlap), *[('cyl16', (.19, .19, .06), (q * .18, -.375, .09), ink, (pi / 2 - .1, 0, 0)) for q in (-1, 1)], *[('ball2', (.05, .03, .05), (q * .18 + .035, -.412, .115), white) for q in (-1, 1)], ('cone8', (.13, .13, .22), (0, -.46, -.03), coral, (pi / 2, 0, 0)), *[('ball2', (.075, .06, .055), (.21 * math.sin(a), -.375 + .055 * abs(math.sin(a)), -.06 - .13 * math.cos(a * 1.1)), ink) for a in np.linspace(-1.25, 1.25, 17)], *[('ball2', (.15, .04, .11), (q * .30, -.29, -.08), mat('cheek', S('#FF8F6B'), .9)) for q in (-1, 1)]]
headp = obj('scarecrow_head', mesh('scarecrow_head', face_), (0, 0, 3.05)); headp.parent = crow; hat = obj('scarecrow_hat', mesh('scarecrow_hat', [('cyl28', (1.42, 1.42, .07), (0, 0, 0), hatm), ('ball4', (.88, .88, .92), (0, 0, .06), hatm), ('cyl28', (1.62, 1.62, .04), (0, 0, -.045), hatm), ('cyl28', (.93, .93, .16), (0, 0, .12), coral), *fringe((.62, 0, -.02), (1, 0, -.2), 5, .16, .1)]), (0, 0, 3.36)); hat.parent = crow
def arm(q): P = [('cyl10', (.34, .34, .98), (.49, 0, 0), shirt, (0, pi / 2, 0)), ('cyl10', (.37, .37, .10), (.95, 0, 0), coral, (0, pi / 2, 0)), *fringe((.98, 0, 0), (1, 0, 0), 9, .30, .16)]; o = obj(f'scarecrow_arm_{q}', mesh('arm', P), (q * .40, 0, 2.46)); o.parent = crow; o.rotation_mode = 'XYZ'; return o
BLOW = SLAM + (HUB - 6) / RING                                                          # the ring reaches the scarecrow
arms = {q: arm(q) for q in (-1, 1)}; near_titan = lambda f: float(sm((f - 560) / 90) * (1 - sm((f - 694) / 16)))
for f in range(1, N + 1):
    w = near_titan(f); hook = math.exp(-((f - 24) / 9) ** 2); blow = math.exp(-((f - BLOW - 4) / 5.5) ** 2); up = float(sm((f - SNIP - 12) / 10) * (1 - .0 * f)); hi = up * (1 + .10 * math.sin((f - SNIP) * .5) * math.exp(-max(0, f - SNIP - 20) / 9)); sway = .025 * math.sin(f * .11); shiver = w * .035 * math.sin(f * 2.4)
    key(crow, 'rotation_euler', f, (-.17 * w + .06 * hook + .26 * blow + .02 * math.sin(f * .09), sway + shiver - .10 * hook, .10)); key(headp, 'rotation_euler', f, (.02 - .20 * w - .05 * up, .05 * math.sin(f * .07), -.45 * hook + .30 * float(sm((f - 716) / 14)) * (1 - up) + .12 * up)); lift_ = max(0, (hi - .45) / .55); key(hat, 'location', f, (.40 * lift_, 0, 3.36 + .10 * hook + .75 * blow + .06 * w * math.sin(f * 1.9) + .62 * lift_)); key(hat, 'rotation_euler', f, (-.16 * w - .06, .06 + .15 * hook + .38 * lift_ + .5 * blow, 0))
    key(arms[1], 'rotation_euler', f, (0, .10 + .10 * math.sin(f * .13) + .25 * shiver * 6 - 1.12 * hi - .55 * blow, 0)); key(arms[-1], 'rotation_euler', f, (0, .12 + .10 * math.sin(f * .13 + 1) - shiver * 1.5 - .25 * hook - .55 * blow, pi))

# ---------------------------------------------------------------- land around the field
def ground():
    m = mat('land', rough=.95); t = m.node_tree; g = G(t); b = t.nodes['Principled BSDF']; p = g('ShaderNodeNewGeometry', out='Position'); x, y, _ = g('ShaderNodeSeparateXYZ', p, out=None).outputs[:3]; q = g('ShaderNodeVectorRotate', p, ins={'Angle': .32}, rotation_type='Z_AXIS'); cell = g('ShaderNodeTexVoronoi', q, ins={'Scale': .0125, 'Randomness': .55}, distance='CHEBYCHEV', out=None); k = g('ShaderNodeSeparateColor', cell.outputs['Color'], out=0)
    r = g('ShaderNodeValToRGB', k, out=None); r.color_ramp.interpolation = 'CONSTANT'; e = r.color_ramp.elements; [e.new(.5) for _ in range(3)]; [(setattr(a, 'position', v), setattr(a, 'color', c4(h))) for a, (v, h) in zip(e, ((0, '#A9A23F'), (.24, '#D9A53C'), (.45, '#7F8F3C'), (.66, '#C98B3A'), (.84, '#94A04A')))]; u, w, _ = g('ShaderNodeSeparateXYZ', q, out=None).outputs[:3]; rows = g.m('SINE', g.m('MULTIPLY', g('GeometryNodeSwitch' if 0 else 'ShaderNodeMix', g.m('GREATER_THAN', k, .45), None, ins={2: u, 3: w}, out=0), 1.5)); land = mixc(g, mr(g, rows, -.6, .9, 0., .30), r.outputs[0], c4('#6E5A2C'))
    ns = g('ShaderNodeTexNoise', p, ins={'Scale': .35, 'Detail': 4.0}); edge = g.m('ADD', g.m('MULTIPLY', g.m('SUBTRACT', ns, .5), 2.2), 0.0); inx = mr(g, g.m('ADD', g.m('ABSOLUTE', x), edge), HALF + 1.2, HALF + .2); iny = g.m('MULTIPLY', mr(g, g.m('ADD', y, edge), -1.2, -.2), mr(g, g.m('ADD', y, edge), DEEP + 1.4, DEEP + .2)); soil = mixc(g, mr(g, ns, .35, .7), c4('#A0683A'), c4('#C68C4C'))
    verge = mr(g, g.m('MAXIMUM', g.m('SUBTRACT', g.m('ABSOLUTE', x), HALF), g.m('SUBTRACT', g.m('ABSOLUTE', g.m('SUBTRACT', y, DEEP / 2)), DEEP / 2)), 10., 6.); c = mixc(g, verge, land, mixc(g, mr(g, ns, .4, .66), c4('#8C9440'), c4('#B7A24A'))); road = g.m('MULTIPLY', mr(g, g.m('ABSOLUTE', g.m('ADD', g.m('ADD', y, 9.5), g.m('MULTIPLY', edge, .5))), 5.4, 4.4), 1.0); c = mixc(g, road, c, mixc(g, mr(g, ns, .3, .7), c4('#D9A066'), c4('#E8B87C'))); t.links.new(mixc(g, g.m('MULTIPLY', inx, iny), c, soil), b.inputs['Base Color']); return m
obj('land', mesh('land', [('box', (2600, 2600, 1), (0, 0, -.5), ground())]), (0, 500, 0))
def ridge(name, y, h, seed, color, wide=1300, low=0):
    r = np.random.default_rng(seed); xs = np.linspace(-wide, wide, 260); z = h * (.62 + sum(a * np.sin(xs * k + p) for a, k, p in zip((.22, .13, .07, .03), np.array([.0052, .0117, .026, .061]) * r.uniform(.85, 1.15, 4), r.uniform(0, 6, 4)))); z = np.maximum(z * (1 - low * np.exp(-((xs - y * .12) / (y * .22)) ** 2)), 1.2); P = [(x, y + 30, 0) for x in xs] + [(x, y, a) for x, a in zip(xs, z)] + [(x, y - 90, -2) for x in xs]; k = len(xs); me = bpy.data.meshes.new(name); me.from_pydata(P, [], [(j * k + i, j * k + i + 1, j * k + k + i + 1, j * k + k + i) for j in (0, 1) for i in range(k - 1)]); m = mat(name, S(color), .95); me.materials.append(m); [setattr(f, 'use_smooth', True) for f in me.polygons]; obj(name, me); return m
hills = [ridge('hills_near', 330, 20, 3, '#A8843F', low=.55), ridge('hills_mid', 520, 46, 8, '#9A6A58', low=.5), ridge('hills_far', 820, 92, 5, '#8A5A78', low=.45)]
leaf = mat('leaves', attr=True, rough=.9); bark = mat('bark', S('#6B4028'), .9); trees = [mesh('tree_round', [('cyl8', (.5, .5, 2.6), (0, 0, 1.2), bark), ('ball3', (4.4, 4.2, 4.0), (0, 0, 4.0), leaf), ('ball3', (3.0, 2.8, 2.8), (1.3, .4, 5.2), leaf), ('ball3', (2.8, 2.8, 2.6), (-1.2, -.5, 5.0), leaf)]), mesh('tree_tall', [('cyl8', (.45, .45, 2), (0, 0, .9), bark), ('ball3', (2.4, 2.4, 9.0), (0, 0, 5.8), leaf)]), mesh('bush', [('ball3', (3.4, 2.6, 2.4), (0, 0, .8), leaf), ('ball3', (2.2, 2.0, 1.8), (1.3, .2, .6), leaf)])]; TR = []
for q in (-1, 1):
    y = -30.
    while y < 210: kind = R.choice([0, 1, 2], p=[.38, .26, .36]); TR.append((q * (HALF + R.uniform(8, 13)), y, kind, R.uniform(.9, 1.5))); y += R.uniform(3.5, 11)
for _ in range(330):
    x, y = R.uniform(-420, 420), R.uniform(205, 420)
    if abs(x) > 60 or y > 262: TR.append((x, y, R.choice([0, 1, 2], p=[.55, .25, .2]), R.uniform(1.1, 2.1)))
for _ in range(90): x = R.choice([-1, 1]) * R.uniform(60, 230); TR.append((x, R.uniform(-20, 205), R.choice([0, 1, 2]), R.uniform(1, 1.9)))
TR = [(x, y, 2 if k == 1 and y > 230 else k, q) for x, y, k, q in TR]      # only the top of a tall tree would stick out of the hill
HOUSE, MILL = np.array([-58., 188.]), np.array([51., 150.]); TR = [q for q in TR if min(math.hypot(q[0] - HOUSE[0], q[1] - HOUSE[1]), math.hypot(q[0] - MILL[0], q[1] - MILL[1])) > 17 and not (q[1] < 158 and q[1] > 90 and abs(q[0]) < 56 and abs(q[0]) > 42 and q[2] < 2)]; A = np.array([(x, y, 0) for x, y, _, _ in TR]); nt = len(TR); c = np.ones((nt, 4)); c[:, :3] = np.array([S('#6F8A3A'), S('#8F9A3C'), S('#C07A34'), S('#5C7A44')])[R.integers(0, 4, nt)]
o, g, gi, done = gn_object('TREES', points('tree_points', A, col=c, kind=np.array([q[2] for q in TR]), size=np.array([q[3] for q in TR]), turn=R.uniform(0, 6, nt)), 'SET'); q = attr(g, 'size'); done(g('GeometryNodeInstanceOnPoints', gi, ins={'Instance': variants(g, trees, 'tree'), 'Pick Instance': True, 'Instance Index': attr(g, 'kind', 'INT'), 'Rotation': g('FunctionNodeAxisAngleToRotation', (0, 0, 1), attr(g, 'turn')), 'Scale': g('ShaderNodeCombineXYZ', q, q, q)}))
wall, roof, pane = mat('wall', S('#F4DCC0'), .9), mat('roof', S('#C9472F'), .8), mat('pane', S('#5A3A4A'), .5, glow=1.0, glow_color=S('#FFC04A')); e = pane.node_tree.nodes['Principled BSDF'].inputs['Emission Strength']
for f, v in ((1, .0), (SNIP + 14, .0), (SNIP + 20, 2.2), (SNIP + 24, 1.5)): e.default_value = v; e.keyframe_insert('default_value', frame=f)
def gable(w, d, h, r, x, y, m=None): a = math.atan2(r, d / 2); L = math.hypot(r, d / 2) + 1.0; return [('box', (w, d, h), (x, y, h / 2), m or wall), *[('box', (w + 1.4, L, .5), (x, y + q * d / 4.2, h + r / 2 - .1), roof, (-q * a, 0, 0)) for q in (-1, 1)], ('box', (w * .985, d * .5, r * .55), (x, y, h + r * .25), m or wall)]
win = lambda x, y, z, w=1.5, h=1.9: [('box', (w + .5, .3, h + .5), (x, y, z), white), ('box', (w, .5, h), (x, y - .1, z), pane)]
H = [*gable(17, 11, 8.5, 6.5, 0, 0), *gable(10, 9, 6, 5, 12, 1), *[q for x in (-6, -2, 2, 6) for q in win(x, -5.6, 5.7)], *[q for x in (-6, 2, 6) for q in win(x, -5.6, 2.4)], *win(-2, -5.6, 2.0, 1.7, 3.2), *[q for x in (10, 14) for q in win(x, -3.6, 3.2)], ('box', (1.6, 1.6, 5), (-5, 1.5, 15), wall), ('cyl20', (7, 7, 17), (-15, 3, 8.5), white), ('ball3', (7.2, 7.2, 5), (-15, 3, 17), roof), *[('cyl20', (7.2, 7.2, .5), (-15, 3, 3 + 4 * i), steel) for i in range(4)]]
o = obj('farmhouse', mesh('farmhouse', H, .1, 1), (*HOUSE, 0), (0, 0, .28), 1.18); tower_ = [('cone16', (11, 11, 40), (0, 0, 20), wall), ('cyl16', (6.4, 6.4, 1), (0, 0, 17.5), wood), ('ball3', (6.4, 6.4, 5.2), (0, 0, 21), roof), *[q for z in (5, 10.5) for q in win(0, -4.9 + z * .17, z, 1.2, 1.7)], ('cyl12', (1.2, 1.2, 3), (0, -3.4, 21), wood, (pi / 2, 0, 0))]
o = obj('windmill', mesh('windmill', [q for q in tower_], .1, 1), (*MILL, 0), (0, 0, -.25), 1.15); sails = obj('sails', mesh('sails', [q for i in range(4) for q in (lambda a: [('box', (.35, .3, 15), (math.sin(a) * 7.5, 0, math.cos(a) * 7.5), wood, (0, a, 0)), ('box', (2.7, .14, 11.5), (math.sin(a) * 9 + math.cos(a) * 1.4, 0, math.cos(a) * 9 - math.sin(a) * 1.4), white, (0, a, 0))])(i * pi / 2 + .3)]), (0, -5.0, 21)); sails.parent = o; key(sails, 'rotation_euler', 1, (0, 0, 0)); key(sails, 'rotation_euler', N, (0, 13, 0)); linear(sails)
posts = [q for x in np.arange(-70, 71, 4.4) if abs(x - 1) > 11 for q in (('box', (.24, .24, 1.7), (x, -2.9, .8), wood, (0, .04 * math.sin(x), 0)), ('box', (4.4, .10, .20), (x + 2.2, -3.0, 1.25), wood), ('box', (4.4, .10, .20), (x + 2.2, -3.0, .7), wood))]; obj('fence', mesh('fence', posts))

# ---------------------------------------------------------------- birds: rest in the crop, rise before the titan, cross the evening sky
feather = mat('bird', S('#4A2B45'), .9); poses = [mesh(f'bird_{i}', [('ball2', (1.0, .26, .22), (0, 0, 0), feather), *[('box', (.42, .85, .05), (0, q * .42 * math.cos(a), .42 * math.sin(a)), feather, (q * a, 0, 0)) for q in (-1, 1)], *[('box', (.30, .70, .04), (-.05, q * (.82 * math.cos(a) + .33 * math.cos(a * .3)), .82 * math.sin(a) + .33 * math.sin(a * .3)), feather, (q * a * .3, 0, 0)) for q in (-1, 1)]]) for i, a in enumerate(np.linspace(-.7, .9, 7))]; B0 = []
for _ in range(16): B0.append((-60, 420, R.uniform(-60, 10), R.uniform(170, 210), R.uniform(38, 52), R.uniform(5, 7), R.uniform(-1, 1), R.uniform(-.3, .3), 1.5))
for _ in range(90): y = R.uniform(35, 165); B0.append((float(F[np.argmax(TY < y + R.uniform(18, 42))]), 720, R.uniform(-34, 34), y, .6, R.normal(0, 7), -R.uniform(12, 26), R.uniform(9, 19), 1.35))
for i in range(18): q = R.choice([-1, 1]); B0.append((84 + i * 1.7 + R.uniform(0, 3), 220, LANE + q * R.uniform(2, 11), XY[ix(90)][1] + R.uniform(-9, 9), .7, q * R.uniform(5, 11), R.uniform(2, 9), R.uniform(6, 10), 1.15))      # startled by the toy
for i in range(23): k = (i + 1) // 2 * (1 if i % 2 else -1); B0.append((700, N + 5, -52 - abs(k) * 3.4 + R.normal(0, .5), 118 + k * 3.2, 34 + R.normal(0, .8), 11.5, .4, .5, 1.9))
B0 = np.array(B0); o, g, gi, done = gn_object('BIRDS', points('bird_points', B0[:, 2:5], t0=B0[:, 0], t1=B0[:, 1], vel=B0[:, 5:8], size=B0[:, 8], ph=R.uniform(0, 7, len(B0))), 'FX'); geo = g('GeometryNodeSetID', gi); fr = g('GeometryNodeInputSceneTime', out='Frame'); age = g.m('DIVIDE', g.m('MAXIMUM', g.m('SUBTRACT', fr, attr(g, 't0')), 0.0), 30.0); alive = g.m('MULTIPLY', g('FunctionNodeCompare', fr, attr(g, 't0'), operation='GREATER_EQUAL'), g('FunctionNodeCompare', fr, attr(g, 't1'), operation='LESS_THAN')); vel = attr(g, 'vel', 'FLOAT_VECTOR'); q = attr(g, 'size'); flap = g('FunctionNodeFloatToInt', g.m('ADD', g.m('MULTIPLY', g.m('SINE', g.m('ADD', g.m('MULTIPLY', fr, .72), attr(g, 'ph'))), 3.0), 3.0), rounding_mode='ROUND'); vx, vy, _ = g('ShaderNodeSeparateXYZ', vel, out=None).outputs[:3]
done(g('GeometryNodeInstanceOnPoints', g('GeometryNodeSetPosition', geo, ins={'Offset': vs(g, vel, age)}), ins={'Selection': alive, 'Instance': variants(g, poses, 'bird'), 'Pick Instance': True, 'Instance Index': flap, 'Rotation': g('FunctionNodeAxisAngleToRotation', (0, 0, 1), g('ShaderNodeMath', vy, vx, operation='ARCTAN2')), 'Scale': g('ShaderNodeCombineXYZ', q, q, q)}))

# ---------------------------------------------------------------- dust, exhaust, black puffs
dust = Smoke('DUST', S('#FFE6AC'), S('#F0AE66'), 1.7, 1.0); fume = Smoke('EXHAUST', S('#FFE9CF'), S('#D9A09A'), 1.35, .95); black = Smoke('BLACK_PUFFS', S('#6A5060'), S('#2A1C2E'), .95, 1.0); U = R.uniform
def at_local(M, f, p): h = HD[ix(f)]; p = np.array(p) * M.s; return (XY[ix(f)][0] + math.cos(h) * p[0] - math.sin(h) * p[1], XY[ix(f)][1] + math.sin(h) * p[0] + math.cos(h) * p[1], p[2])
for M, f0, f1, ev, r in ((toy, 1, TAP, 3, .30), (monster, TAP + 3, STALL + 8, 1, 3.6)):
    for f in range(f0, f1, ev): dust.emit(f, at_local(M, f, (FRONT * .6, U(-1.3, 1.3), .15)), (U(-1, 1) * M.s ** .5, U(-1, 1) * M.s ** .5, U(.3, 1.2) * M.s ** .5), r * .35, r * U(.8, 1.3), U(.7, 1.5), .40)
    for f in range(f0, f1, 5 if M is not monster else 4): fume.emit(f, at_local(M, f, (-.12, -.50, 2.2) if M is not monster else (-.95, U() * 0 + (1 if f % 8 < 4 else -1) * .4, 2.35)), (0, 0, 2.2 * M.s ** .6), .09 * M.s, .30 * M.s, .9, .5)
for f in range(712, SNIP + 40, 6): fume.emit(f, at_local(toy, f, (-.12, -.5, 2.2)), (0, 0, 2.4), .1, .34, .8, .6)
PUFF = [STALL - 5, STALL + 4, STALL + 11, STALL + 19]
for f in PUFF:
    for q in (-1, 1):                                                                      # the stacks never cough together: own delay, own size, side wind
        late, big_, wind = (0, 1.25)[q > 0] * 3 + U(0, 1.5), U(.65, 1.35), U(3, 4.5)
        for j in range(8): black.emit(f + late + j * .8, at_local(monster, f, (-.95, q * .4, 2.35 + .05 * j)), (wind * 2 + U(-3, 3), U(-2, 2), U(5, 15)), .5, U(1.5, 3.1) * big_, U(.45, .8), .95, 2.2, 1.5)
C0 = np.array([*stop, 5.]); dust.burst(30, SHRINK - 1, C0, 30, 6.0, .55, 4, .1, a=.9); gold_ = Smoke('GOLD_DUST', S('#FFF6CC'), S('#FFC548'), 1.7, 1.12); gold_.burst(16, SHRINK - 1, C0, 22, 5.0, .42, 3, .15, a=1.)
for f in range(SHRINK + 3, LAST - 1, 3): fume.emit(f, at_local(toy, f, (-.12, -.5, 2.2)), (U(-1, 1), 0, 2.4), .15, .6, .4, .7)
for f, x in ((TAP, 5),): dust.burst(22, f, (*XY[ix(f)], x * .3), 7 * x ** .6, 1.6 * x, 1.0, x * .4, .15, a=.7)
for _ in range(26): gold_.emit(GO + U(0, 3), (U(-30, 30), HUB + 6, U(0, 8)), (U(-60, 60), 0, U(10, 60)), 6, U(12, 26), U(.5, .9), .9, 2.4, 0)                                # the comet hits the ground behind the crest
for _ in range(60): x_ = U(-44, 44); dust.emit(SLAM - 1 + U(0, 3), (x_, TY[ix(SLAM)] + U(-12, 2), 1), (x_ * U(.4, 1.6), -U(8, 60), U(8, 34)), 4, U(9, 18), U(1.0, 1.9), 1., 1.7, 1)       # the slam
for f in range(SLAM, SLAM + 29):                                                          # the ring carries a low wall of dust and straw
    r_ = (f - SLAM + 1.5) * RING
    for _ in range(26):
        x_ = U(-46, 46)
        if abs(x_) < r_ and HUB - math.sqrt(r_ * r_ - x_ * x_) > 13: d_ = np.array([x_, -math.sqrt(r_ * r_ - x_ * x_)]) / r_; gold_.emit(f, (x_, HUB + d_[1] * r_, .8), (*d_ * RING * 30 * .7, U(2, 7)), 1.2, U(2.6, 5.2), U(.3, .5), .62, .6, 0); q = 5; chips.emit(np.full(q, f) + R.uniform(0, 1, q), np.c_[x_ + R.normal(0, 1, q), HUB + d_[1] * r_ + R.normal(0, 1, q), np.full(q, .8)], np.c_[d_[0] * R.uniform(30, 90, q), d_[1] * R.uniform(30, 90, q), R.uniform(9, 21, q)], 1.25 * R.uniform(.6, 1.2, q), SC[R.integers(0, 3, q)], 1.0, 22., .2)
for f in range(SLAM + 2, 640):
    y, k = TY[ix(f)], float(np.interp(f, [SLAM, 545, 612, 640], [.4, 1, 1, .1])); vy = (TY[ix(f + 1)] - y) * 30
    for _ in range(9): gold_.emit(f, (U(-40, 40), y - U(2, 6), U(1, 5) * k), (U(-3, 3), vy, U(1, 9) * k), 2.5 * k, U(4.5, 8) * k, U(.35, .6), .55, .15, 0)
for f in range(SLAM - 2, 700):
    y = TY[ix(f)]
    if y < -14: continue
    for _ in range(5 if y > 30 else 2): dust.emit(f, (U(-40, 40), y - U(1, 7), .8), (U(-6, 6), -U(38, 62), U(3, 11)), 2.5, U(5, 10) * (1 if y > 30 else .5), U(.7, 1.3), .9, .75, .8)
    if y > 20: [dust.emit(f, (q * U(36, 42), y + U(0, 6), 2), (q * U(12, 34), U(-34, -4), U(5, 17)), 4, U(9, 17), U(1.5, 2.8), 1.25, 1.3, 1.8) for q in (-1, 1, -1, 1)]
    if f % 2 == 0: [fume.emit(f, (q * 1.14 * 27 + U(-1, 1), y + FRONT * 27 + 19, 3.8 * 27 + TZ[ix(f)]), (0, 6, 16), 3, U(10, 16), 1.8, .6, 1.5, 3) for q in (-1, 1)]
for f in range(690, 712): [dust.emit(f, (U(-30, 30), U(2, 60), 1.2), (U(-2, 2), U(-3, 3), U(.5, 3)), 2, U(5, 9), U(1.4, 2.6), .5, 1.6, .4) for _ in range(2)]
for f, k in ((786, 7), (JOY[0][0] + JOY[0][1], 6), (JOY[1][0] + JOY[1][1], 4)): dust.burst(k, f, at_local(toy, f, (.4, 0, .1)), 2.6, .8, .8, .4, .1, a=.7)
for f in (JOY[0][0] - 1, JOY[0][0] + 2, JOY[1][0]): fume.emit(f, at_local(toy, f, (-.12, -.5, 2.2)), (.4, 0, 4.2), .16, .62, .9, .95)      # toots
dust.build(.1); fume.build(None); black.build(.2); gold_.build(.1)

# ---------------------------------------------------------------- burst parts, comet, rolling wave of straw
def toss(name, me, p, v, spin_, r, f0=SHRINK - 1, g_=24.):
    """a loose part: ballistic flight, bounces, comes to rest; the titan drives over it later"""
    o = obj(name, me, col='FX'); o.rotation_mode = 'QUATERNION'; p, v = np.array(p, float), np.array(v, float); ax, w = np.array(spin_[:3], float), spin_[3]; an = 0; key(o, 'hide_render', 1, True); key(o, 'hide_render', f0, False)
    for f in range(f0, 640):
        o.location = p; o.keyframe_insert('location', frame=f); o.rotation_quaternion = qaxis(ax, an); o.keyframe_insert('rotation_quaternion', frame=f); v[2] -= g_ / FPS; p += v / FPS; an += w / FPS
        if p[2] < r: p[2] = r; v[2] = abs(v[2]) * .42 if abs(v[2]) > 3 else 0; v[:2] *= .7; w *= .72
        if TY[ix(f)] < p[1] + 4: key(o, 'hide_render', f, True); break
    linear(o)
cap = mesh('stack_cap', [('cyl20', (3.4, 3.4, 2.0), (0, 0, 0), coral), ('cyl20', (2.5, 2.5, 2.1), (0, 0, 0), dark)], .2); lid = mesh('hood', [('box', (6.5, 5, .5), (0, 0, 0), white), ('box', (5.6, 4.2, .7), (0, 0, .1), navy)], .15); x_, y_ = stop
toss('burst_wheel', monster.wheels[0].data, (x_ - 6, y_ - 3, 7), (-15, 3, 15), (0, 1, .15, -7), 3.6); toss('burst_wheel_2', monster.wheels[-1].data, (x_ + 6, y_, 6), (17, 5, 12), (0, 1, -.2, 6), 3.1); toss('burst_cap', cap, (x_ + 3, y_, 16), (9, 2, 21), (1, .3, 0, 9), 1.2); toss('burst_cap_2', cap, (x_ - 3, y_, 16), (-10, 1, 17), (1, -.4, 0, -8), 1.2); toss('burst_hood', lid, (x_, y_, 13), (3, 9, 24), (.4, 1, 0, 7), .5)
ARC = np.stack([(1 - t) ** 3 * np.array([*stop, 1.6]) + 3 * (1 - t) ** 2 * t * np.array([stop[0] - 5, stop[1] + 8, 62.]) + 3 * (1 - t) * t * t * np.array([-2, HUB - 16, 74.]) + t ** 3 * np.array([0, HUB + 4, 0.]) for t in np.linspace(0, 1, 90)]); alen = np.r_[0, np.cumsum(np.linalg.norm(np.diff(ARC, axis=0), axis=1))]; alen /= alen[-1]
HEADK, TAILK = [(1, -.2), (LAST + 1, -.02), (LAST + 4, .10), (GO, 1.02), (N, 1.02)], [(1, -.8), (LAST + 4, -.55), (GO, .25), (GO + 13, 1.05), (N, 1.05)]
def comet():
    """gold trail: a tube along the arc, lit only between a running tail and a running head"""
    m = bpy.data.materials.new('comet'); m.use_nodes = True; t = m.node_tree; t.nodes.clear(); g = G(t); m.surface_render_method = 'BLENDED'; m.use_transparent_shadow = False; a = g('ShaderNodeAttribute', attribute_type='GEOMETRY', attribute_name='along', out='Fac'); hd, tl = keyed(t, HEADK, 'head'), keyed(t, TAILK, 'tail'); q = g.m('DIVIDE', g.m('SUBTRACT', a, tl), g.m('MAXIMUM', g.m('SUBTRACT', hd, tl), .01)); q = g.m('MULTIPLY', g.m('MINIMUM', g.m('MAXIMUM', q, 0.0), 1.0), g.m('LESS_THAN', a, hd)); face_on = g('ShaderNodeLayerWeight', .5, out='Facing'); al = g.m('MULTIPLY', g.m('POWER', q, .8), g.m('SUBTRACT', 1.0, g.m('MULTIPLY', g.m('POWER', face_on, 2.0), .97)))
    g('ShaderNodeOutputMaterial', g('ShaderNodeMixShader', al, g('ShaderNodeBsdfTransparent'), g('ShaderNodeEmission', mixc(g, g.m('MULTIPLY', g.m('POWER', q, 2.0), g.m('POWER', g.m('SUBTRACT', 1.0, face_on), 2.2)), c4('#FF8F12'), c4('#FFF0B0')), 1.25)))
    P, k = [], 10
    for i in range(90):
        d = ARC[min(i + 1, 89)] - ARC[max(i - 1, 0)]; d /= np.linalg.norm(d); e1 = np.cross(d, (1, 0, 0)); e1 /= np.linalg.norm(e1); e2 = np.cross(d, e1); r = .35 + 1.1 * min(1, alen[i] * 8) + 2.9 * alen[i]; P += [tuple(ARC[i] + (e1 * math.cos(2 * pi * j / k) + e2 * math.sin(2 * pi * j / k)) * r) for j in range(k)]
    me = bpy.data.meshes.new('comet_trail'); me.from_pydata(P, [], [(i * k + j, i * k + (j + 1) % k, i * k + k + (j + 1) % k, i * k + k + j) for i in range(89) for j in range(k)]); me.materials.append(m); a = me.attributes.new('along', 'FLOAT', 'POINT'); a.data.foreach_set('value', np.repeat(alen, k).astype('f4')); [setattr(f, 'use_smooth', True) for f in me.polygons]; o = obj('comet_trail', me, col='FX'); o.visible_shadow = False; key(o, 'hide_render', 1, True); key(o, 'hide_render', LAST + 1, False); key(o, 'hide_render', GO + 14, True)
    core = mat('comet_core', S('#FFF0A8'), glow=2.2); o = obj('comet_head', mesh('comet_head', [('ball3', (2, 2, 2), (0, 0, 0), core)]), col='FX'); o.visible_shadow = False; key(o, 'hide_render', 1, True); key(o, 'hide_render', LAST, False); key(o, 'hide_render', GO + 2, True); l = bpy.data.lights.new('comet_light', 'POINT'); l.color = S('#FFC24A'); l.shadow_soft_size = 3; l.use_shadow = False; lo = obj('comet_light', l, col='LIGHT_CAMERA'); key(l, 'energy', 1, 0); key(l, 'energy', LAST - 1, 0)
    for f in range(LAST, GO + 6):
        u = float(np.clip(np.interp(f, *zip(*HEADK)), 0, 1)); p = [float(np.interp(u, alen, ARC[:, c])) for c in range(3)]; key(o, 'location', f, p); key(o, 'scale', f, (float(np.interp(f, [LAST, LAST + 1, LAST + 3, GO], [.4, 1.9, 1.9, 5.0])),) * 3); key(lo, 'location', f, (p[0], p[1] - 6, p[2] + 5)); key(l, 'energy', f, float(np.interp(f, [LAST, LAST + 1, LAST + 6, GO, GO + 5], [4e3, 1.6e4, 4e4, 5e5, 0])))
    for f in range(LAST + 1, GO): u = float(np.clip(np.interp(f, *zip(*HEADK)), 0, 1)); p = [float(np.interp(u, alen, ARC[:, c])) for c in range(3)]; [gold_e.append((f + U(0, 1), p)) for _ in range(9)]
gold_e = []; comet(); ember = mat('ember', S('#FFC23A'), glow=2.0); sparks = Debris('SPARKS', mesh('spark', [('ico', (1, 1, 1), (0, 0, 0), ember)]), floor=.2)
for f, p in gold_e: sparks.emit(f, np.array(p) + R.normal(0, 1.0, 3), R.normal(0, 8, 3), U(.22, .62), U(.5, 1.0), g=9)
sparks.burst(40, LAST, (*stop, 1.8), 17, .30, .7, (3, 14)); sparks.build()
surf = mat('straw_surf', attr=True, rough=.7, glow=.85); surf_me = mesh('surf_chip', [('box', (1, .13, .13), (0, 0, 0), surf), ('box', (.42, .22, .18), (.36, 0, .02), surf, (0, .16, 0))]); surf_o = obj('proto_surf', surf_me, col='PROTOTYPES')
def bow_wave(k=14000):
    """a surf of straw rolling in front of the cutter, 76 units wide: every stalk circles in closed form around the crest line"""
    r = np.random.default_rng(8); o, g, gi, done = gn_object('BOW_WAVE', points('bow_points', np.c_[r.uniform(-HALF - 1, HALF + 1, k), np.zeros((k, 2))], col=np.array([(*S(h), 1) for h in ('#FFC93F', '#FFD968', '#F9B52C')])[r.integers(0, 3, k)], ph=r.uniform(0, 2 * pi, k), rad=np.sqrt(r.uniform(.12, 1, k)), size=r.uniform(1.0, 2.5, k), ax=r.normal(size=(k, 3))), 'FX'); geo = g('GeometryNodeSetID', gi); sec = g('GeometryNodeInputSceneTime', out='Seconds'); x = g('ShaderNodeSeparateXYZ', g('GeometryNodeInputPosition'), out=0); amp = keyed(o.modifiers[0].node_group, [(1, 0.), (SLAM + 1, 0.), (SLAM + 9, .7), (556, 1.), (612, 1.), (628, .42), (642, 0.), (N, 0.)], 'height of the wave')
    h = g.m('ADD', 1.0, g.m('ADD', g.m('MULTIPLY', g.m('SINE', g.m('ADD', g.m('MULTIPLY', x, .21), g.m('MULTIPLY', sec, 5.1))), .26), g.m('MULTIPLY', g.m('SINE', g.m('SUBTRACT', g.m('MULTIPLY', x, .53), g.m('MULTIPLY', sec, 7.3))), .20))); R_ = g.m('MULTIPLY', g.m('MULTIPLY', g.m('MULTIPLY', h, amp), 4.6), attr(g, 'rad')); th = g.m('ADD', attr(g, 'ph'), g.m('MULTIPLY', sec, 8.5)); y0 = g('ShaderNodeSeparateXYZ', g('GeometryNodeObjectInfo', bend, out='Location', transform_space='ORIGINAL'), out=1)
    q = g('ShaderNodeCombineXYZ', x, g.m('SUBTRACT', g.m('SUBTRACT', y0, g.m('MULTIPLY', amp, 4.0)), g.m('MULTIPLY', R_, g.m('SINE', th))), g.m('ADD', g.m('MULTIPLY', g.m('MULTIPLY', h, amp), 4.3), g.m('MULTIPLY', R_, g.m('COSINE', th)))); w = g.m('MULTIPLY', attr(g, 'size'), g.m('MINIMUM', g.m('MULTIPLY', amp, 1.4), 1.0))
    done(g('GeometryNodeInstanceOnPoints', g('GeometryNodeSetPosition', geo, ins={'Position': q}), ins={'Selection': g.m('GREATER_THAN', amp, .02), 'Instance': g('GeometryNodeObjectInfo', surf_o, out='Geometry'), 'Rotation': g('FunctionNodeAxisAngleToRotation', attr(g, 'ax', 'FLOAT_VECTOR'), g.m('ADD', g.m('MULTIPLY', sec, 9.0), attr(g, 'ph'))), 'Scale': g('ShaderNodeCombineXYZ', w, w, w)})); LOG['bow_wave'] = k

# ---------------------------------------------------------------- light
el = [(1, 17.), (TAP, 15.5), (STALL, 10.5), (GO, 9.), (CLEAR, 8.), (N, 4.)]; key_sun = sun(5.2, (0, 0, 0), S('#FFB566'), .035)
for f, e in el: key(key_sun, 'rotation_euler', f, (-math.radians(90 - e), 0, math.radians(SUNZ)))
for f, e in ((1, 5.8), (STALL, 5.4), (CLEAR, 5.4), (SNIP + 6, 4.4), (N - 6, 2.2)): key(key_sun.data, 'energy', f, e)
flash(SHRINK, (*(stop + np.array([3., -14.])), 14), 5.5e4, S('#FFD070'), 5); flash(GO, (0, HUB - 14, 26), 6e5, S('#FFD070'), 8); fill = sun(1.5, (52, 0, 24), S('#FFE4D6'), .3); weak = sun(.5, (52, 0, 24), S('#FFD9B8'), .3); hero = bpy.data.collections.new('HERO_LIGHT'); ALL = [o for c in ('SET', 'PLAYBACK') for o in bpy.data.collections[c].objects if o.type == 'MESH']      # machines and scarecrow get the full front light, the crop keeps its long shadows
for o in ALL:
    if any(o.name.startswith(q) for q in ('toy', 'comb', 'mons', 'titan', 'scare', 'BALES', 'farm', 'windm', 'sails')): hero.objects.link(o)
rest_ = bpy.data.collections.new('FIELD_LIGHT'); [rest_.objects.link(o) for o in ALL if o.name not in hero.objects]; fill.light_linking.receiver_collection = hero; weak.light_linking.receiver_collection = rest_
for q in (fill, weak): q.data.use_shadow = False; q.data.specular_factor = .2
for q, k in ((fill, 1.5), (weak, .55)):
    for f, e in ((1, 1.), (GO, 1.), (CLEAR, 1.), (N - 6, 1.05)): key(q.data, 'energy', f, k * e)
head = [spot((q * 12, 300, 20), (q * 12, 0, 0), 0, S('#FFE0A0'), .9, 1.5) for q in (-1, 1)]
for q, o in zip((-1, 1), head):
    o.data.use_shadow = False; key(o.data, 'energy', 1, 0); key(o.data, 'energy', SLAM - 8, 0)      # dark until the titan is up, or the lamps light the haze from frame 1
    for f in range(SLAM - 5, 712, 3): key(o, 'location', f, (q * 14, TY[ix(f)] + 10, 34 + TZ[ix(f)])); key(o, 'rotation_euler', f, (-math.radians(62), 0, 0)); key(o.data, 'energy', f, 9e4 if TY[ix(f)] > -4 else 0)
for m in list(bpy.data.materials):
    if m.node_tree and 'Principled BSDF' in m.node_tree.nodes: hazed(m, *((430., 40., .80) if m in hills else (460., 30., .82)))
fog_box('haze', S('#FFC58A'), .0010, (240, 330, 70), (0, 130, 35), .55, 1, 330)
sc.eevee.volumetric_tile_size = '8'; sc.eevee.volumetric_samples = 48; contact(1.6); bloom(.95, .32, .6)

# ---------------------------------------------------------------- camera: one take
class Take:
    """keys: (frame, weight of the machine 0..1, offset xyz, distance, pitch, yaw[, lens]); target = machine * weight + fixed point * (1 - weight) + offset"""
    anchor = (0., 11., 0.)
    def __init__(s, keys, shakes): s.k = keys; s.sh = shakes; d = bpy.data.cameras.new('camera'); d.clip_end = 1800; d.clip_start = .15; d.sensor_height = d.sensor_width = 36; s.o = sc.camera = obj('camera', d, col='LIGHT_CAMERA'); a = gauss(XY.copy(), 7); a[F >= SHRINK] = gauss(np.where((F >= SHRINK)[:, None], stop[None], XY), 3)[F >= SHRINK]; s.a = np.c_[a, 0 * a[:, 0]]
    def path(s, fmt):
        K = s.k[fmt]; f = np.arange(1, N + 1); fs = [k[0] for k in K]; col = lambda q: pchip(f, fs, q); w = col([k[1] for k in K])[:, None]; off = np.stack([col([k[2][i] for k in K]) for i in range(3)], 1); d = np.exp(col([math.log(k[3]) for k in K])); p, y = np.radians(col([k[4] for k in K])), np.radians(col([k[5] for k in K])); lens = col([k[6] if len(k) > 6 else (34 if fmt == '916' else 28) for k in K]); t = s.a[ix(1):ix(N) + 1] * w + np.array(s.anchor) * (1 - w) + off; q = np.c_[t, d, p, y, lens]; q = gauss(q, 3); t, d, p, y, lens = q[:, :3], q[:, 3], q[:, 4], q[:, 5], q[:, 6]; return t + d[:, None] * np.stack([np.sin(y) * np.cos(p), -np.cos(y) * np.cos(p), np.sin(p)], 1), t, lens
    def set(s, fmt):
        P, T, L = s.path(fmt); d = s.o.data; s.o.animation_data_clear(); d.animation_data_clear(); d.sensor_fit = 'VERTICAL' if fmt == '916' else 'HORIZONTAL'; r = np.random.default_rng(1); w = r.normal(size=(N + 9, 3)); w = gauss(w, 1) * 1.6; e = None
        for i in range(N):
            f = i + 1; a = sum(p * math.exp(-(f - f0) / dc) for f0, p, dc in s.sh if f >= f0) + rumble(f); D = np.linalg.norm(P[i] - T[i]); e = (Vector(T[i]) - Vector(P[i])).to_track_quat('-Z', 'Y').to_euler('XYZ', e) if e else (Vector(T[i]) - Vector(P[i])).to_track_quat('-Z', 'Y').to_euler(); s.o.location = Vector(P[i]) + Vector(w[i]) * a * D * .006; s.o.rotation_euler = (e.x + w[i][1] * a * .0045, e.y + w[i][2] * a * .004, e.z + w[i][0] * a * .003); s.o.keyframe_insert('location', frame=f); s.o.keyframe_insert('rotation_euler', frame=f); d.lens = float(L[i]); d.keyframe_insert('lens', frame=f)
rumble = lambda f: 0 if f < SLAM else float(np.interp(TY[ix(f)], [-90, -50, 0, 60, 173], [0, 1.1, 2.1, .8, .15]))
MID = lambda d: [(SHRINK, 1, (1, 0, 6.5), d, 11, 12), (491, 1, (0, 0, 2.6), 20, 11, 9), (LAST + 1, 1, (0, 1, 3.4), 20, 9, 8)]
CAM = Take({'916': [(-20, 1, (0, -.5, .9), 7.8, 15, 47), (1, 1, (0, -.5, .9), 8.0, 15, 46), (80, 1, (0, -.6, .8), 9.6, 17, 41), (TAP - 26, 1, (0, -.8, 1.0), 11.5, 18, 36), (TAP - 2, 1, (0, -4, 3), 31, 18, 31), (TAP + 11, 1, (0, -7, 7.5), 65, 15, 29), (236, 1, (0, -5, 7.6), 57, 10, 36), (306, 1, (1.5, -3, 7.4), 44, 5, 47), (372, 1, (.8, -3, 7.2), 49, 7, 30), (STALL, 1, (.6, -3, 6.8), 52, 10, 16), *MID(52),
                    (SLAM, .05, (3.6, 1, 9.8), 24, -8, 0, 26.5), (545, 0, (2.0, 1, 9.5), 24, -9, 0, 25.5), (578, 0, (-1.2, 1, 9.0), 23.5, -10.5, 0, 23.5), (602, 0, (-2.8, .5, 8.0), 22.5, -11, 0, 23), (640, 0, (-1.2, 0, 6.6), 20.5, -12, 0, 27), (690, 0, (.1, 0, 6.0), 20, -9, 0, 32), (716, 0, (.4, -1, 4.3), 18.5, -2, 1), (746, 0, (.3, -3, 3.6), 16.5, 2, 2), (SNIP, 0, (-1.4, -3.4, 3.5), 16.2, 3, 3), (790, 0, (-3.5, -3.0, 3.7), 17, 4, 4), (N + 14, 0, (-3.8, .2, 4.4), 26.5, 15, 4.5)],
            '169': [(-20, 1, (0, -.5, .7), 6.8, 13, 49), (1, 1, (0, -.5, .7), 6.9, 13, 48), (80, 1, (0, -.6, .7), 8.4, 15, 43), (TAP - 26, 1, (0, -.8, .9), 10, 16, 38), (TAP - 2, 1, (0, -4, 3), 28, 16, 33), (TAP + 11, 1, (0, -7, 7.5), 56, 13, 31), (236, 1, (0, -5, 7.4), 47, 8, 38), (306, 1, (1.5, -2, 6.6), 38, 4.5, 49), (372, 1, (.8, -2, 7), 42, 6, 32), (STALL, 1, (.6, -2, 7), 48, 10, 18), *MID(56),
                    (SLAM, .05, (8.2, 0, 9.6), 23, -9, 0, 20), (545, 0, (6.6, 0, 9.4), 23, -9.7, 0, 19), (578, 0, (3.0, 0, 9.0), 22.5, -11, 0, 17), (602, 0, (.6, 0, 8.2), 21.5, -11.5, 0, 17), (640, 0, (.6, 0, 7.0), 20.3, -12, 0, 22), (690, 0, (.4, 0, 6.2), 20, -9, 0, 26), (716, 0, (.4, -1, 4.4), 18, -2, 1), (746, 0, (.4, -3, 3.2), 15, 2, 2), (SNIP, 0, (-1.2, -2.4, 2.7), 15.6, 3.5, 3), (790, 0, (-3.0, -2.0, 2.7), 16.4, 5, 4), (N + 14, 0, (-3.4, -.6, 3.0), 25, 14, 4)]}, [(TAP, 1.4, 6), (SHRINK - 1, 1.5, 5), (SLAM, 1.5, 6), (BLOW, .5, 5)])
chips.build('FLYING_STRAW', mesh('straw_chip', [('box', (1, .11, .11), (0, 0, 0), straw), ('box', (.42, .19, .15), (.36, 0, .02), straw, (0, .16, 0))]), [CAM.path(k)[0] for k in ('916', '169')])
hazed(straw); bow_wave()
# ---------------------------------------------------------------- facts for the overlay and the sound
rate = np.array([(((tc >= f) & (tc < f + 1)).sum()) for f in range(1, N + 1)]); hx, hy = {'916': (18 / 34 * 9 / 16, 18 / 34), '169': (18 / 28, 18 / 28 * 9 / 16)}, None
def screen(fmt, f, p):
    P, T, L = CAM.path(fmt); i = f - 1; back = P[i] - T[i]; back /= np.linalg.norm(back); r = np.cross([0, 0, 1], back); r /= np.linalg.norm(r); u = np.cross(back, r); d = np.array(p) - P[i]; z = -d @ back; ax, ay = (18 / L[i] * 9 / 16, 18 / L[i]) if fmt == '916' else (18 / L[i], 18 / L[i] * 9 / 16); return [round(float(.5 + d @ r / z / ax / 2), 3), round(float(.5 - d @ u / z / ay / 2), 3), round(float(z), 1)]
def boxes(fmt, f):
    """screen boxes (x0, y0, x1, y1) of the titan, its cutter, the scarecrow and the toy"""
    B = lambda P: [round(float(v), 2) for q in [[screen(fmt, f, p)[:2] for p in P]] for v in (*np.min(q, 0), *np.max(q, 0))]
    y, z = TY[ix(f)], TZ[ix(f)]; o = dict(head=B([(x, y + 9, h + z) for x in (-HALF, HALF) for h in (2, 34)])) if GO <= f < 625 else {}
    if o: o['titan'] = B([(q * 1.3 * 27, y + FRONT * 27 + 8, h * 27 + z) for q in (-1, 1) for h in (.3, 3.74)] + [(0, y + FRONT * 27 + 12, 3.55 * 27 + z)])
    o['crow'] = B([(SCARE[0] + q, 6, h) for q in (-1.9, 1.9) for h in (0, 4.1)])
    if f <= TAP or f > 705: q = HD[ix(f)]; c, s_ = math.cos(q), math.sin(q); o['toy'] = B([(XY[ix(f)][0] + a * c - b * s_, XY[ix(f)][1] + a * s_ + b * c, h) for a in (-1.5, 2.2) for b in (-1.4, 1.4) for h in (0, 2)])
    return o
data = dict(share=[round(float(v), 4) for v in share], rate=rate.tolist(), tap=TAP, stall=STALL, shrink=SHRINK, last=LAST, go=GO, slam=SLAM, blow=round(BLOW), clear=CLEAR, snip=SNIP, bite=round(float(tc[tuft].min())), hops=[a + n for a, n, _ in JOY], puffs=PUFF, rise=T0F, titan=[round(float(TY[ix(f)]), 1) for f in range(1, N + 1)], speed=[round(float(v), 2) for v in np.gradient(DIST)[ix(1):ix(N) + 1] * FPS], land=[(f, round(x, 1), round(y, 1), round(z, 2)) for f, x, y, z in sorted(land)], straw=n * 6)
if os.environ.get('DRY'):
    print('LOG', json.dumps(LOG))
    for k in ('916', '169'):
        for f in [*range(60, 111, 10), *range(511, 621, 8), *range(716, N + 1, 12)]: print(k, f, round(float(TY[ix(f)])), json.dumps(boxes(k, f)))
    raise SystemExit
finish(CAM, data, samples=int(os.environ.get('SAMPLES', 16 if DRAFT else 24)), shutter=.4)
