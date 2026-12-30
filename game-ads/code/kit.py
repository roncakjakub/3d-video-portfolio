"""Shared toolkit for the ad scenes (Blender 5.x, no add-ons).

Idea: simulate once, then play back from transform textures.
  Bullet  - steps a rigid-body world frame by frame; a Python callback may teleport, freeze or release bodies on the way
  Pool    - thousands of transforms stored in two float images (row = frame, column = element), instanced by ONE Geometry Nodes object
  Smoke, Debris - light particle helpers that write into the same kind of Pool
The finished .blend has a handful of objects, opens fast and needs no re-bake.
"""
import bmesh, bpy, json, math, os, random, sys, time
import numpy as np
from mathutils import Euler, Matrix, Quaternion, Vector
rng = np.random.default_rng(7); FPS = 30; T0 = time.time(); ARG = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else ['out']; OUT = os.path.abspath(ARG[0]); LOG = {}
os.makedirs(OUT, exist_ok=True)

def start(frames, seed=1):
    global sc, N
    bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene; N = sc.frame_end = frames; sc.render.fps = FPS; random.seed(seed)
    for n in ('SET', 'PLAYBACK', 'FX', 'PROTOTYPES', 'LIGHT_CAMERA'): c = bpy.data.collections.new(n); sc.collection.children.link(c)
    bpy.data.collections['PROTOTYPES'].hide_render = True; return sc
def link(o, col='SET'): bpy.data.collections[col].objects.link(o); return o
def obj(name, data, loc=(0, 0, 0), rot=(0, 0, 0), scale=(1, 1, 1), col='SET'):
    o = bpy.data.objects.new(name, data); o.location = loc; o.rotation_euler = rot; o.scale = (scale,) * 3 if isinstance(scale, (int, float)) else scale; return link(o, col)
def key(o, path, f, v, idx=-1):
    if idx < 0: setattr(o, path, v)
    else: getattr(o, path)[idx] = v
    o.keyframe_insert(path, frame=f, index=idx)
def linear(o):
    for l in o.animation_data.action.layers:
        for s in l.strips:
            for b in s.channelbags:
                for c in b.fcurves:
                    for k in c.keyframe_points: k.interpolation = 'LINEAR'

# ---------------------------------------------------------------- materials
def mat(name, color=(.8, .8, .8), rough=.5, glow=0, metal=0, coat=0, attr=False, glow_color=None):
    """attr=True takes the colour from the per-instance attribute 'col'; its alpha multiplies the glow"""
    m = bpy.data.materials.new(name); m.use_nodes = True; b = m.node_tree.nodes['Principled BSDF']; b.inputs['Base Color'].default_value = (*color, 1); b.inputs['Roughness'].default_value = rough; b.inputs['Metallic'].default_value = metal; b.inputs['Coat Weight'].default_value = coat
    if glow: b.inputs['Emission Color'].default_value = (*(glow_color or color), 1); b.inputs['Emission Strength'].default_value = glow
    if attr:
        t = m.node_tree; a = t.nodes.new('ShaderNodeAttribute'); a.attribute_type = 'INSTANCER'; a.attribute_name = 'col'; t.links.new(a.outputs['Color'], b.inputs['Base Color'])
        if glow: t.links.new(a.outputs['Color'], b.inputs['Emission Color']); q = t.nodes.new('ShaderNodeMath'); q.operation = 'MULTIPLY'; q.inputs[1].default_value = glow; t.links.new(a.outputs['Alpha'], q.inputs[0]); t.links.new(q.outputs[0], b.inputs['Emission Strength'])
    return m

# ---------------------------------------------------------------- meshes
def mesh(name, parts, bevel=0, seg=2):
    """parts: [(kind, size xyz, location, material[, rotation euler])], kinds: box cyl cone ball ico"""
    me = bpy.data.meshes.new(name); bm = bmesh.new(); ms = []
    for p in parts:
        kind, d, loc, m = p[:4]; rot = Euler(p[4]).to_matrix() if len(p) > 4 else None
        if m not in ms: ms.append(m); me.materials.append(m)
        t = bmesh.new()
        if kind == 'box': bmesh.ops.create_cube(t, size=1)
        elif kind[:4] == 'cone': bmesh.ops.create_cone(t, cap_ends=True, segments=int(kind[4:] or 8), radius1=.5, radius2=0, depth=1)
        elif kind[:3] == 'cyl': bmesh.ops.create_cone(t, cap_ends=True, segments=int(kind[3:] or 20), radius1=.5, radius2=.5, depth=1)
        elif kind == 'ico': bmesh.ops.create_icosphere(t, subdivisions=1, radius=.5)
        else: bmesh.ops.create_icosphere(t, subdivisions=int(kind[4:] or 3), radius=.5)
        for v in t.verts: v.co = Vector([v.co[i] * d[i] for i in range(3)])
        if bevel and kind == 'box': bmesh.ops.bevel(t, geom=t.edges[:], offset=min(bevel, min(d) * .45), segments=seg, affect='EDGES', profile=.5)
        for v in t.verts: v.co = (rot @ v.co if rot else v.co) + Vector(loc)
        for f in t.faces: f.material_index = ms.index(m); f.smooth = kind[:4] == 'ball' or (kind[:3] == 'cyl' and len(f.verts) == 4)
        tm = bpy.data.meshes.new('t'); t.to_mesh(tm); t.free(); bm.from_mesh(tm); bpy.data.meshes.remove(tm)
    bm.to_mesh(me); bm.free(); return me
def text(body, size, m, loc, rot=(math.pi / 2, 0, 0), extrude=.1, col='SET'):
    c = bpy.data.curves.new('text', 'FONT'); c.body = body; c.font = bpy.data.fonts.load('C:/Windows/Fonts/ariblk.ttf', check_existing=True); c.size = size; c.extrude = extrude; c.align_x = c.align_y = 'CENTER'; c.materials.append(m); return obj('text_' + body, c, loc, rot, col=col)

# ---------------------------------------------------------------- node helper
class G:
    def __init__(s, tree): s.t = tree
    def __call__(s, kind, *inp, out=0, **props):
        n = s.t.nodes.new(kind); ins = props.pop('ins', {})
        for k, v in props.items(): setattr(n, k, v)
        for k, v in list(enumerate(inp)) + list(ins.items()):
            if v is None: continue
            if isinstance(v, bpy.types.NodeSocket): s.t.links.new(v, n.inputs[k])
            else: n.inputs[k].default_value = v
        return n if out is None or not n.outputs else n.outputs[out]
    def m(s, op, *v): return s('ShaderNodeMath', *v, operation=op)
    def vm(s, op, *v, out=0): return s('ShaderNodeVectorMath', *v, operation=op, out=out)
def gn_object(name, me, col):
    o = obj(name, me, col=col); t = bpy.data.node_groups.new(name, 'GeometryNodeTree'); t.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry'); t.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry'); t.is_modifier = True
    o.modifiers.new('instances', 'NODES').node_group = t; g = G(t); gi = t.nodes.new('NodeGroupInput').outputs[0]; go = t.nodes.new('NodeGroupOutput').inputs[0]; return o, g, gi, lambda s: t.links.new(s, go)

# ---------------------------------------------------------------- transform-texture playback
def _image(name, a):          # a: (frames, n, 4)
    h, w = a.shape[:2]; im = bpy.data.images.new(name, w, h, alpha=True, float_buffer=True, is_data=True); im.pixels.foreach_set(a.astype('f4').ravel()); im.update(); im.pack(); return im
class Pool:
    """P[f, i] = x y z scale, Q[f, i] = quaternion wxyz; f = frame - 1. cards=True: Q[f, i] = (alpha, spin, -, -) and the element faces the camera"""
    def __init__(s, name, me, n, cards=False, col='PLAYBACK'):
        s.name, s.me, s.n, s.cards, s.c = name, me, n, cards, col; s.P = np.zeros((N, n, 4), 'f4'); s.Q = np.zeros((N, n, 4), 'f4'); s.col = np.ones((n, 4), 'f4'); s.Q[..., 0] = 0 if cards else 1
    def build(s, shadow=True):
        P, Q = s.P, s.Q
        for rng_ in (range(1, N), range(N - 2, -1, -1)):       # hidden frames copy the nearest visible position, so nothing streaks
            for f in rng_: g = f - 1 if rng_.step == 1 else f + 1; h = (P[f, :, 3] <= 0) & ((P[g, :, 3] > 0) | (P[g, :, :3] != 0).any(1)); P[f, h, :3] = P[g, h, :3]
        if not s.cards:
            for f in range(1, N): d = (Q[f] * Q[f - 1]).sum(1) < 0; Q[f, d] *= -1
        me = bpy.data.meshes.new(s.name + '_points'); me.from_pydata(P[0, :, :3].tolist(), [], []); a = me.attributes.new('col', 'FLOAT_COLOR', 'POINT'); a.data.foreach_set('color', s.col.ravel()); a = me.attributes.new('rnd', 'FLOAT', 'POINT'); a.data.foreach_set('value', rng.random(s.n).astype('f4'))
        pr = obj('proto_' + s.name, s.me, col='PROTOTYPES'); o, g, gi, done = gn_object(s.name, me, s.c); ip, iq = _image(s.name + '_pos', P), _image(s.name + '_rot', Q)
        t = g.m('SUBTRACT', g('GeometryNodeInputSceneTime', out='Frame'), 1.0); f0 = g.m('FLOOR', t); fr = g.m('SUBTRACT', t, f0); u = g.m('DIVIDE', g.m('ADD', g('GeometryNodeInputIndex'), .5), float(s.n)); S = []
        for im in (ip, iq):
            ab = []
            for k in (.5, 1.5):
                uv = g('ShaderNodeCombineXYZ', u, g.m('DIVIDE', g.m('ADD', f0, k), float(N))); n = g('GeometryNodeImageTexture', None, uv, out=None, interpolation='Closest', extension='EXTEND'); n.inputs['Image'].default_value = im; ab.append((n.outputs['Color'], n.outputs['Alpha']))
            c = g('ShaderNodeMix', data_type='RGBA', ins={0: fr, 6: ab[0][0], 7: ab[1][0]}, out=2); al = g('ShaderNodeMix', ins={0: fr, 2: ab[0][1], 3: ab[1][1]}, out=0); q = g('FunctionNodeSeparateColor', c, out=None); S.append([*q.outputs[:3], al])
        (x, y, z, sc_), (qw, qx, qy, qz) = S; geo = g('GeometryNodeSetPosition', gi, ins={'Position': g('ShaderNodeCombineXYZ', x, y, z)})
        if s.cards:
            geo = g('GeometryNodeStoreNamedAttribute', geo, ins={'Name': 'fade', 'Value': qw}); cam_ = g('GeometryNodeObjectInfo', g('GeometryNodeInputActiveCamera'), out='Rotation'); rot = g('FunctionNodeRotateRotation', cam_, ins={'Rotate By': g('ShaderNodeCombineXYZ', 0.0, 0.0, qx)}, rotation_space='LOCAL')
        else: rot = g('FunctionNodeQuaternionToRotation', qw, qx, qy, qz)
        keep = g('GeometryNodeDeleteGeometry', geo, g('FunctionNodeCompare', sc_, .0005, operation='LESS_THAN')); ins = g('GeometryNodeInstanceOnPoints', keep, ins={'Instance': g('GeometryNodeObjectInfo', pr, out='Geometry'), 'Rotation': rot, 'Scale': g('ShaderNodeCombineXYZ', sc_, sc_, sc_)}); done(ins); o.visible_shadow = shadow; LOG[s.name] = s.n; return o

# ---------------------------------------------------------------- rigid bodies
class Bullet:
    def __init__(s, substeps=10, iters=14, gravity=-9.81):
        bpy.ops.rigidbody.world_add(); s.w = sc.rigidbody_world; s.c = bpy.data.collections.new('SIM'); sc.collection.children.link(s.c); s.w.collection = s.c; s.w.substeps_per_frame = substeps; s.w.solver_iterations = iters; s.w.point_cache.frame_end = N; sc.gravity = (0, 0, gravity); s.o = []; s.spec = []; s.extra = []
    def add(s, me, loc, rot=None, mass=1, shape='BOX', **kw):
        o = bpy.data.objects.new('b', me); o.rotation_mode = 'QUATERNION'; o.location = loc
        if rot is not None: o.rotation_quaternion = rot if len(rot) == 4 else Euler(rot).to_quaternion()
        s.c.objects.link(o); s.o.append(o); s.spec.append((mass, shape, kw)); return len(s.o) - 1
    def static(s, me, loc=(0, 0, 0), rot=(0, 0, 0), shape='BOX', friction=.7, restitution=.05, animated=False, scale=(1, 1, 1)):
        o = bpy.data.objects.new('static', me); o.location = loc; o.rotation_euler = rot; o.scale = scale; s.c.objects.link(o); s.extra.append((o, shape, friction, restitution, animated)); return o
    def setup(s, **default):
        d = dict(friction=.6, restitution=.03, linear_damping=.05, angular_damping=.15, use_deactivation=True, use_start_deactivated=True, deactivate_linear_velocity=.35, deactivate_angular_velocity=.45, use_margin=True, collision_margin=.0); d.update(default); vl = bpy.context.view_layer
        for lst, typ in ((s.o, 'ACTIVE'), ([e[0] for e in s.extra], 'PASSIVE')):
            if not lst: continue
            for o in vl.objects.selected: o.select_set(False)
            for o in lst: o.select_set(True)
            vl.objects.active = lst[0]; bpy.ops.rigidbody.objects_add(type=typ)
        for o, (m, sh, kw) in zip(s.o, s.spec):
            r = o.rigid_body; r.mass = m; r.collision_shape = sh
            for k, v in {**d, **kw}.items(): setattr(r, k, v)
        for o, sh, fr, re, an in s.extra: r = o.rigid_body; r.collision_shape = sh; r.friction = fr; r.restitution = re; r.kinematic = an; r.use_margin = True; r.collision_margin = 0 if sh in ('BOX', 'MESH') else .02
    def run(s, callback=None, frames=None):
        """returns P (frames, n, 3), Q (frames, n, 4); callback(f, P, Q) runs after every frame and may edit bodies"""
        n = len(s.o); M = np.empty(16 * n, 'f4'); PP, QQ = np.zeros((N, n, 3), 'f4'), np.zeros((N, n, 4), 'f4'); t = time.time(); holder = bpy.data.collections.new('SIM_ACTIVE'); [holder.objects.link(o) for o in s.o]
        for f in range(1, (frames or N) + 1):
            sc.frame_set(f); holder.objects.foreach_get('matrix_world', M); m = M.reshape(n, 4, 4); T = m[:, 3, :3] if abs(m[:, 3, :3]).sum() >= abs(m[:, :3, 3]).sum() else m[:, :3, 3]; R = m[:, :3, :3].transpose(0, 2, 1) if T.base is not None and abs(m[:, 3, :3]).sum() >= abs(m[:, :3, 3]).sum() else m[:, :3, :3]
            PP[f - 1] = T; QQ[f - 1] = quat(R)
            if callback: callback(f, PP[f - 1], QQ[f - 1])
        if frames and frames < N: PP[frames:] = PP[frames - 1]; QQ[frames:] = QQ[frames - 1]
        bpy.data.collections.remove(holder); LOG['rigid_bodies'] = LOG.get('rigid_bodies', 0) + n; LOG['physics_s'] = round(LOG.get('physics_s', 0) + time.time() - t, 1); return PP, QQ
    def clear(s):
        bpy.ops.rigidbody.world_remove(); bpy.data.batch_remove([*s.o, *[e[0] for e in s.extra]]); bpy.data.collections.remove(s.c)
def quat(R):
    """rotation matrices (n,3,3) -> quaternions wxyz"""
    t = np.stack([1 + R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2], 1 + R[:, 0, 0] - R[:, 1, 1] - R[:, 2, 2], 1 - R[:, 0, 0] + R[:, 1, 1] - R[:, 2, 2], 1 - R[:, 0, 0] - R[:, 1, 1] + R[:, 2, 2]], 1); a, b, c = R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]; d, e, g = R[:, 1, 0] + R[:, 0, 1], R[:, 0, 2] + R[:, 2, 0], R[:, 2, 1] + R[:, 1, 2]
    C = np.stack([np.stack([t[:, 0], a, b, c], 1), np.stack([a, t[:, 1], d, e], 1), np.stack([b, d, t[:, 2], g], 1), np.stack([c, e, g, t[:, 3]], 1)], 1); q = C[np.arange(len(R)), t.argmax(1)]; return q / np.linalg.norm(q, axis=1, keepdims=True)
def qmul(a, b):
    w1, x1, y1, z1 = np.moveaxis(a, -1, 0); w2, x2, y2, z2 = np.moveaxis(b, -1, 0); return np.stack([w1*w2-x1*x2-y1*y2-z1*z2, w1*x2+x1*w2+y1*z2-z1*y2, w1*y2-x1*z2+y1*w2+z1*x2, w1*z2+x1*y2-y1*x2+z1*w2], -1)
def qaxis(ax, an): ax = np.asarray(ax, 'f4'); ax = ax / np.linalg.norm(ax, axis=-1, keepdims=True); an = np.asarray(an, 'f4')[..., None]; return np.concatenate([np.cos(an / 2) * np.ones_like(ax[..., :1]), ax * np.sin(an / 2)], -1)

# ---------------------------------------------------------------- particles
def smoke_material(name, light, dark, dens=1, glow=1):
    m = bpy.data.materials.new(name); m.use_nodes = True; t = m.node_tree; t.nodes.clear(); g = G(t); m.surface_render_method = 'BLENDED'; m.use_transparent_shadow = False
    A = lambda n, o: g('ShaderNodeAttribute', attribute_type='INSTANCER', attribute_name=n, out=o); co = g('ShaderNodeTexCoord', out='Object'); w = g.m('MULTIPLY', A('rnd', 'Fac'), 90.0)
    n1 = g('ShaderNodeTexNoise', noise_dimensions='4D', ins={'Vector': co, 'W': w, 'Scale': 1.35, 'Detail': 4.5, 'Roughness': .58}); n2 = g('ShaderNodeTexNoise', noise_dimensions='4D', ins={'Vector': co, 'W': w, 'Scale': 2.4, 'Detail': 3.0}); ln = g.vm('LENGTH', co, out='Value')
    ss = lambda v, a, b: g('ShaderNodeMapRange', interpolation_type='SMOOTHSTEP', ins={'Value': v, 'From Min': a, 'From Max': b}); al = g.m('MULTIPLY', g.m('MULTIPLY', ss(g.m('ADD', ln, g.m('MULTIPLY', g.m('SUBTRACT', n1, .5), 1.5)), .88, .42), ss(ln, .99, .75)), g.m('MULTIPLY', A('fade', 'Fac'), dens))
    nm = g.vm('NORMALIZE', g('ShaderNodeVectorTransform', co, vector_type='VECTOR', convert_from='OBJECT', convert_to='WORLD')); sh = g.m('ADD', g.m('MULTIPLY', g.m('MULTIPLY', g.vm('DOT_PRODUCT', nm, (-.45, -.1, .88), out='Value'), ln), .55), n2)
    r = g('ShaderNodeValToRGB', sh, out=None); e = r.color_ramp.elements; e[0].position, e[1].position = .25, .85; e[0].color, e[1].color = (*dark, 1), (*light, 1); g('ShaderNodeOutputMaterial', g('ShaderNodeMixShader', al, g('ShaderNodeBsdfTransparent'), g('ShaderNodeEmission', r.outputs[0], float(glow)))); return m
class Smoke:
    """soft camera-facing noise cards"""
    def __init__(s, name, light, dark, dens=.8, glow=1, clock=None): s.name = name; s.m = smoke_material(name, light, dark, dens, glow); s.e = []; s.clock = clock or (lambda f: f / FPS)
    def emit(s, f, p, v, r0, r1, life, a=.8, drag=3.2, rise=.5): s.e.append((int(f), tuple(p), tuple(v), r0, r1, life, a, drag, rise))
    def burst(s, n, f, p, speed, size, life, spread=.4, up=.3, bias=(0, 0, 0), a=.8, flat=1):
        for _ in range(n): d = Vector((random.gauss(0, 1), random.gauss(0, 1), random.gauss(0, 1) * flat)).normalized(); d.z = abs(d.z) * .8 + up; d += Vector(bias); s.emit(f, Vector(p) + d * spread, d * random.uniform(.4, 1) * speed, size * .3, size * random.uniform(.6, 1.2), life * random.uniform(.6, 1.2), a)
    def build(s, floor=0):
        if not s.e: return
        me = bpy.data.meshes.new(s.name); me.from_pydata([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)], [], [(0, 1, 2, 3)]); me.materials.append(s.m); p = Pool(s.name, me, len(s.e), True, 'FX'); ck = np.array([s.clock(f) for f in range(N + 2)])
        for i, (f0, x, v, r0, r1, life, a, drag, rise) in enumerate(s.e):
            f0 = max(f0, 1); fs = np.arange(f0, N + 1); t = ck[fs] - ck[f0]; k = t < life; fs, t = fs[k], t[k]; q = t / life; e = (1 - np.exp(-drag * t)) / drag; r = r0 + (r1 - r0) * (1 - np.exp(-3.5 * q)); X = np.array(x)[None] + np.array(v)[None] * e[:, None]; X[:, 2] += rise * t
            if floor is not None: X[:, 2] = np.maximum(X[:, 2], floor + r * .42)
            p.P[fs - 1, i, :3] = X; p.P[fs - 1, i, 3] = r; p.Q[fs - 1, i, 0] = a * np.minimum(1, q * 14 + .35) * (1 - q) ** 1.25; p.Q[fs - 1, i, 1] = random.uniform(0, 6.28) + random.uniform(-.5, .5) * t
        p.build(shadow=False)
class Debris:
    """ballistic chips and coins with a floor bounce"""
    def __init__(s, name, me, clock=None, floor=0): s.name, s.me, s.e, s.floor = name, me, [], floor; s.clock = clock or (lambda f: f / FPS)
    def emit(s, f, p, v, size, life=2.6, col=(1, 1, 1, 1), g=9.81): s.e.append((int(max(f, 1)), p, v, size, life, col, g))
    def burst(s, n, f, p, speed, size, life=2.2, up=(4, 9), cols=((1, 1, 1, 1),), spread=.3, jitter=0):
        for _ in range(n): a = random.uniform(0, 6.283); q = random.uniform(.3, 1) * speed; s.emit(f + random.randint(0, jitter), Vector(p) + Vector((random.uniform(-1, 1), random.uniform(-1, 1), random.uniform(-1, 1))) * spread, (math.cos(a) * q, math.sin(a) * q, random.uniform(*up)), size * random.uniform(.7, 1.3), life, random.choice(cols))
    def build(s):
        if not s.e: return
        p = Pool(s.name, s.me, len(s.e), col='FX')
        for i, (f0, x, v, size, life, c, g) in enumerate(s.e):
            x, v = np.array(x, float), np.array(v, float); ax = rng.normal(size=3); sp = rng.uniform(4, 12); an = rng.uniform(0, 6); p.col[i] = c; h = s.floor + size * .4; t0 = s.clock(f0)
            for f in range(f0, N + 1):
                t = s.clock(f) - t0; d = (s.clock(f) - s.clock(f - 1)) if f > f0 else 0; q = t / life
                if q >= 1: break
                v[2] -= g * d; x = x + v * d; an += sp * d
                if x[2] < h: x[2] = h; v[2] = abs(v[2]) * .38 if abs(v[2]) > 1.2 else 0; v[:2] *= .55; sp *= .5
                p.P[f - 1, i] = (*x, size * (1 if q < .8 else (1 - q) * 5)); p.Q[f - 1, i] = qaxis(ax, an)
        p.build()

# ---------------------------------------------------------------- light, camera, output
def world(ambient, strength, sky=None):
    w = bpy.data.worlds.new('world'); sc.world = w; w.use_nodes = True; t = w.node_tree; g = G(t); b = t.nodes['Background']; b.inputs[0].default_value = (*ambient, 1); b.inputs[1].default_value = strength
    if sky:
        z = g('ShaderNodeSeparateXYZ', g('ShaderNodeTexCoord', out='Generated'), out=2); r = g('ShaderNodeValToRGB', g('ShaderNodeMapRange', z, -.05, .55), out=None); e = r.color_ramp.elements; e[0].color, e[1].color = (*sky[0], 1), (*sky[1], 1); t.links.new(g('ShaderNodeMixShader', g('ShaderNodeLightPath', out='Is Camera Ray'), b.outputs[0], g('ShaderNodeBackground', r.outputs[0], 1.0)), t.nodes['World Output'].inputs[0])
def sun(energy, rot, color=(1, .95, .86), angle=.05): l = bpy.data.lights.new('sun', 'SUN'); l.energy = energy; l.angle = angle; l.color = color; return obj('sun', l, rot=[math.radians(r) for r in rot], col='LIGHT_CAMERA')
def area(loc, target, size, energy, color=(1, 1, 1)): l = bpy.data.lights.new('area', 'AREA'); l.size = size; l.energy = energy; l.color = color; o = obj('area', l, loc, col='LIGHT_CAMERA'); o.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler(); return o
def flash(f, p, e, color=(1, .7, .4), dur=5): l = bpy.data.lights.new('flash', 'POINT'); l.color = color; l.shadow_soft_size = 1; l.use_shadow = False; obj('flash', l, p, col='LIGHT_CAMERA'); [key(l, 'energy', k, v) for k, v in ((f - 1, 0), (f, e), (f + dur, 0))]
smooth = lambda t: (lambda t: t * t * (3 - 2 * t))(min(max(t, 0), 1))
class Camera:
    """keys per format: [(frame, position, target[, lens])]; path via Catmull-Rom so moves never stop dead"""
    def __init__(s, k916, k169, lens=(30, 26), shakes=(), clip=600): s.k = {'916': k916, '169': k169}; s.l = {'916': lens[0], '169': lens[1]}; s.sh = shakes; d = bpy.data.cameras.new('camera'); d.clip_end = clip; d.sensor_height = d.sensor_width = 36; s.o = sc.camera = obj('camera', d, col='LIGHT_CAMERA')
    def set(s, fmt):
        d = s.o.data; s.o.animation_data_clear(); d.sensor_fit = 'VERTICAL' if fmt == '916' else 'HORIZONTAL'; d.lens = s.l[fmt]; K = s.k[fmt]; F = np.array([k[0] for k in K], float); V = np.array([[*k[1], *k[2]] for k in K], float); T = np.gradient(V, F, axis=0) if len(K) > 1 else V * 0; T[[0, -1]] = 0; r = np.random.default_rng(1)
        for f in range(1, N + 1):
            i = int(np.clip(np.searchsorted(F, f, 'right') - 1, 0, max(len(K) - 2, 0))); h = (F[i + 1] - F[i]) if len(K) > 1 else 1; t = min(max((f - F[i]) / h, 0), 1); v = V[i] if len(K) == 1 else (2*t**3-3*t**2+1)*V[i] + (t**3-2*t**2+t)*h*T[i] + (-2*t**3+3*t**2)*V[i+1] + (t**3-t**2)*h*T[i+1]
            a = sum(p * math.exp(-(f - f0) / dc) for f0, p, dc in s.sh if f >= f0); p, q = Vector(v[:3]) + Vector((r.uniform(-1, 1), 0, r.uniform(-1, 1))) * a, Vector(v[3:]); s.o.location = p; s.o.rotation_euler = (q - p).to_track_quat('-Z', 'Y').to_euler(); s.o.keyframe_insert('location', frame=f); s.o.keyframe_insert('rotation_euler', frame=f)
def finish(cam, data=None, samples=32, view='Standard', shutter=.45, look=None):
    r = sc.render; r.engine = 'BLENDER_EEVEE'; e = sc.eevee; e.taa_render_samples = samples; r.use_motion_blur = shutter > 0; r.motion_blur_shutter = shutter; e.motion_blur_steps = 1; r.image_settings.file_format = 'JPEG'; r.image_settings.quality = 93; sc.view_settings.view_transform = view
    if look: sc.view_settings.look = look
    json.dump(data or {}, open(OUT + '/data.json', 'w')); st = [int(x) for x in ARG[ARG.index('--stills') + 1].split(',')] if '--stills' in ARG else []; LOG['build_s'] = round(time.time() - T0, 1)
    for k, W, H in (('916', 1080, 1920), ('169', 1920, 1080)):
        r.resolution_x, r.resolution_y = W, H; cam.set(k); r.resolution_percentage = 100; r.filepath = f'{OUT}/f{k}/'
        if not st or '--save' in ARG: bpy.ops.wm.save_as_mainfile(filepath=f'{OUT}/scene-{k}.blend', compress=True)
        r.resolution_percentage = 34; t = time.time()
        for f in st: sc.frame_set(f); r.filepath = f'{OUT}/s{k}_{f:04d}.jpg'; bpy.ops.render.render(write_still=True)
        if st: LOG['still_s'] = round((time.time() - t) / len(st), 2)
    print('LOG', json.dumps(LOG))
