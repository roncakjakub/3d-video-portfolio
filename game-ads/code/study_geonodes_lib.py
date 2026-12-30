"""Geometry Nodes helpers for very large instance counts (works on top of kit.py; tested in study_geonodes_*.py)."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy, math, numpy as np, kit
from kit import G, gn_object, obj

def points(name, xyz, **attrs):
    """vertex-only mesh from an (n,3) array; attrs: (n,) float or int arrays, (n,3) vectors, (n,4) colours"""
    xyz = np.asarray(xyz, 'f4'); me = bpy.data.meshes.new(name); me.vertices.add(len(xyz)); me.vertices.foreach_set('co', xyz.ravel())
    for k, v in attrs.items():
        v = np.asarray(v); kind, field = ('FLOAT_COLOR', 'color') if v.ndim == 2 and v.shape[1] == 4 else ('FLOAT_VECTOR', 'vector') if v.ndim == 2 else ('INT', 'value') if v.dtype.kind == 'i' else ('FLOAT', 'value')
        me.attributes.new(k, kind, 'POINT').data.foreach_set(field, v.astype('i4' if kind == 'INT' else 'f4').ravel())
    me.update(); return me
def vs(g, v, k): return g('ShaderNodeVectorMath', v, operation='SCALE', ins={3: k})
def attr(g, name, kind='FLOAT'): return g('GeometryNodeInputNamedAttribute', name, data_type=kind)
def variants(g, meshes, name):
    """one geometry holding every mesh as a separate instance, in list order; feed it to Instance on Points with Pick Instance"""
    c = bpy.data.collections.new('VAR_' + name); bpy.data.collections['PROTOTYPES'].children.link(c)
    for i, m in enumerate(meshes): c.objects.link(bpy.data.objects.new(f'{name}_{i:03d}', m))       # Collection Info sorts by name
    n = g('GeometryNodeCollectionInfo', out=0, transform_space='ORIGINAL', ins={'Collection': c, 'Separate Children': True, 'Reset Children': True}); return n
def stable_ids(o):
    """repair motion blur of an existing kit.Pool: give the points an id before Delete Geometry renumbers them"""
    t = o.modifiers[0].node_group; d = next(n for n in t.nodes if n.bl_idname == 'GeometryNodeDeleteGeometry'); s = d.inputs[0].links[0].from_socket; g = G(t); t.links.new(g('GeometryNodeSetID', s), d.inputs[0])

def cut_times(xy, path, frames, half, length):
    """first frame at which a moving rectangle (path(f) -> x, y, heading; ahead of the pivot by `length`) covers each point; never = 1e6"""
    t = np.full(len(xy), 1e6, 'f4')
    for f in range(1, frames + 1):
        x, y, h = path(f); d = xy - (x, y); u = d[:, 0] * math.cos(h) + d[:, 1] * math.sin(h); v = -d[:, 0] * math.sin(h) + d[:, 1] * math.cos(h); t[(t > 1e5) & (abs(v) < half) & (u > -length) & (u < length)] = f
    return t
def grad_mat(name, root, height, rough=.6):
    """instance colour 'col' at the tip, dark root colour below: fakes the occlusion inside dense grass"""
    m = kit.mat(name, attr=True, rough=rough); t = m.node_tree; g = G(t); b = t.nodes['Principled BSDF']; c = b.inputs['Base Color'].links[0].from_socket; z = g('ShaderNodeSeparateXYZ', g('ShaderNodeTexCoord', out='Object'), out=2)
    t.links.new(g('ShaderNodeMix', data_type='RGBA', ins={0: g('ShaderNodeMapRange', z, .05, height), 6: (*root, 1), 7: c}, out=2), b.inputs['Base Color']); return m
def wheat(name, me, whole, short, mower, bend=1.1, reach=2.2):
    """me needs col, tcut, rnd, vel. Standing or cut stalk = Pick Instance; bending = lean away from the mower + wind; cuttings = closed-form ballistics"""
    o, g, gi, done = gn_object(name, me, 'PLAYBACK'); geo = g('GeometryNodeSetID', gi); tm = g('GeometryNodeInputSceneTime', out=None); fr, sec = tm.outputs['Frame'], tm.outputs['Seconds']; pos, tc, rnd = g('GeometryNodeInputPosition'), attr(g, 'tcut'), attr(g, 'rnd')
    age = g.m('DIVIDE', g.m('SUBTRACT', fr, tc), 30.0); cut = g('FunctionNodeCompare', age, 0.0, operation='GREATER_EQUAL'); K = len(whole)
    mp = g('GeometryNodeObjectInfo', mower, out='Location', transform_space='ORIGINAL'); d = g.vm('SUBTRACT', pos, mp); near = g('ShaderNodeMapRange', g.vm('LENGTH', d, out='Value'), ins={'From Min': reach + 2.0, 'From Max': reach, 'To Min': 0.0, 'To Max': bend}, interpolation_type='SMOOTHSTEP')
    p = g('ShaderNodeSeparateXYZ', pos, out=None); w = g.m('MULTIPLY', g.m('ADD', g.m('SINE', g.m('SUBTRACT', g.m('ADD', g.m('MULTIPLY', p.outputs[0], .35), g.m('MULTIPLY', p.outputs[1], .22)), g.m('MULTIPLY', sec, 2.6))), .4), .16); w = g.m('ADD', w, g.m('MULTIPLY', g.m('SINE', g.m('ADD', g.m('MULTIPLY', sec, 5.0), g.m('MULTIPLY', rnd, 6.28))), .06))
    lean = g.vm('ADD', vs(g, g.vm('NORMALIZE', d), near), vs(g, (.85, .5, 0), w)); axis = g.vm('CROSS_PRODUCT', (0, 0, 1), lean); tilt = g('FunctionNodeAxisAngleToRotation', axis, g.vm('LENGTH', lean, out='Value'))
    yaw = g('FunctionNodeAxisAngleToRotation', (0, 0, 1), g.m('MULTIPLY', rnd, 6.28)); rot = g('FunctionNodeRotateRotation', yaw, ins={'Rotate By': tilt}, rotation_space='GLOBAL'); rot = g('GeometryNodeSwitch', cut, rot, yaw, input_type='ROTATION')
    idx = g('GeometryNodeSwitch', cut, g('FunctionNodeFloatToInt', g.m('MULTIPLY', rnd, K - .001), rounding_mode='FLOOR'), K, input_type='INT'); sz = g.m('ADD', g.m('MULTIPLY', g.m('FRACT', g.m('MULTIPLY', rnd, 37.0)), .35), .8)
    a = g('GeometryNodeInstanceOnPoints', geo, ins={'Instance': variants(g, [*whole, short], name), 'Pick Instance': True, 'Instance Index': idx, 'Rotation': rot, 'Scale': g('ShaderNodeCombineXYZ', sz, sz, sz)})
    live = g.m('MULTIPLY', cut, g('FunctionNodeCompare', age, .8, operation='LESS_THAN')); fly = g.vm('ADD', vs(g, attr(g, 'vel', 'FLOAT_VECTOR'), age), g('ShaderNodeCombineXYZ', 0.0, 0.0, g.m('ADD', g.m('MULTIPLY', g.m('MULTIPLY', age, age), -4.9), .5)))
    b = g('GeometryNodeInstanceOnPoints', g('GeometryNodeSetPosition', geo, ins={'Offset': fly, 'Selection': live}), ins={'Selection': g.m('MULTIPLY', live, g('FunctionNodeCompare', rnd, .45, operation='LESS_THAN')), 'Instance': variants(g, whole, name + '_cut'), 'Pick Instance': True, 'Instance Index': 0, 'Rotation': g('FunctionNodeAxisAngleToRotation', attr(g, 'vel', 'FLOAT_VECTOR'), g.m('MULTIPLY', age, 11.0)), 'Scale': g.m('MULTIPLY', g('ShaderNodeMapRange', age, .45, .8, 1.0, 0.0), .8)})
    j = g('GeometryNodeJoinGeometry', out=None); g.t.links.new(b, j.inputs[0]); g.t.links.new(a, j.inputs[0]); done(j.outputs[0]); return o

def walker(name, K=16, A=.24, low=False, skin=None, shirt=None, trousers=None, shoes=None):
    """K poses of a 1 m toy person facing +X, feet at z=0. The stance foot travels linearly, so it does not slide when phase = distance / (4 A)"""
    out = []
    for k in range(K):
        q = k / K; P = []; bob = .035 * math.cos(4 * math.pi * (q - .25)); legs = []
        for side, ph in ((1, q), (-1, (q + .5) % 1)):
            if ph < .5: fx, fz = A * (1 - 4 * ph), 0
            else: u = (ph - .5) * 2; fx, fz = -A * math.cos(math.pi * u), .16 * math.sin(math.pi * u)
            hip = np.array([0, side * .09, .40 + bob]); foot = np.array([fx, side * .09, .05 + fz]); d = foot - hip; L = np.linalg.norm(d); P.append(('box' if low else 'cyl8', (.13, .13, L), tuple((hip + foot) / 2), trousers, (0, math.atan2(-d[0], -d[2]) , 0)))
            if not low: P.append(('box', (.20, .12, .09), (fx + .03, side * .09, .05 + fz), shoes))
            aa = -fx / A * .9; P.append(('box' if low else 'cyl8', (.09, .09, .30), (-math.sin(aa) * .13, side * .24, .70 + bob - math.cos(aa) * .13), shirt, (0, aa, 0)))
        P += [('box' if low else 'cyl12', (.28, .36, .38), (0, 0, .60 + bob), shirt), ('ball1' if low else 'ball2', (.40, .40, .40), (.02, 0, .97 + bob), skin)]; out.append(kit.mesh(f'{name}_{k:02d}', P, 0 if low else .03, 1))
    return out

def surface(solid):
    """(X,Y,Z) bool grid -> indices of voxels with at least one open side, plus baked occlusion 0..1 (share of open space nearby)"""
    s = np.pad(solid, 2); core = s[2:-2, 2:-2, 2:-2]; hid = core.copy(); occ = np.zeros(core.shape, 'f4')
    for ax in range(3):
        for d in (-1, 1): hid &= np.roll(s, d, ax)[2:-2, 2:-2, 2:-2]
    for d in np.ndindex(5, 5, 5): occ += np.roll(s, [x - 2 for x in d], (0, 1, 2))[2:-2, 2:-2, 2:-2]
    i = np.argwhere(core & ~hid); return i, 1 - occ[tuple(i.T)] / 125
def ballistic(xyz, vel, size, g=9.81, floor=0, pile=True):
    """closed-form flight for cubes: landing time and height. Landing spots are snapped to a grid and stacked, so heaps do not interpenetrate"""
    n = len(xyz); h = np.full(n, floor + size / 2, 'f4'); vel = vel.astype('f4').copy(); tl = lambda h: (vel[:, 2] + np.sqrt(np.maximum(vel[:, 2] ** 2 + 2 * g * np.maximum(xyz[:, 2] - h, 0), 0))) / g
    for _ in range(3 if pile else 1):
        t = tl(h); cell = np.round((xyz[:, :2] + vel[:, :2] * t[:, None]) / size).astype('i8'); vel[:, :2] = (cell * size - xyz[:, :2]) / np.maximum(t, 1e-3)[:, None]
        if pile: ky = cell[:, 0] * 1000003 + cell[:, 1]; o = np.lexsort((t, ky)); kk = ky[o]; st = np.r_[True, kk[1:] != kk[:-1]]; idx = np.arange(n); rank = idx - np.maximum.accumulate(np.where(st, idx, 0)); h[o] = floor + size / 2 + rank * size
    return vel, tl(h)
def voxels(name, me_points, cube, size, g_=9.81):
    """points need col, rel (release frame), tl (flight seconds), vel, ax (0/1 axis), spin (whole quarter turns). Exact, seekable, no cache"""
    o, g, gi, done = gn_object(name, me_points, 'PLAYBACK'); fr = g('GeometryNodeInputSceneTime', out='Frame'); t = g.m('MINIMUM', g.m('MAXIMUM', g.m('DIVIDE', g.m('SUBTRACT', fr, attr(g, 'rel')), 30.0), 0.0), attr(g, 'tl'))
    off = g.vm('ADD', vs(g, attr(g, 'vel', 'FLOAT_VECTOR'), t), g('ShaderNodeCombineXYZ', 0.0, 0.0, g.m('MULTIPLY', g.m('MULTIPLY', t, t), -g_ / 2))); a = attr(g, 'ax'); rot = g('FunctionNodeAxisAngleToRotation', g('ShaderNodeCombineXYZ', a, g.m('SUBTRACT', 1.0, a), 0.0), g.m('MULTIPLY', g.m('MULTIPLY', g.m('DIVIDE', t, g.m('MAXIMUM', attr(g, 'tl'), .01)), attr(g, 'spin')), math.pi / 2))
    pr = obj('proto_' + name, cube, col='PROTOTYPES'); geo = g('GeometryNodeSetPosition', g('GeometryNodeSetID', gi), ins={'Offset': off}); show = g('FunctionNodeCompare', fr, attr(g, 'show'), operation='GREATER_EQUAL')
    done(g('GeometryNodeInstanceOnPoints', geo, ins={'Selection': show, 'Instance': g('GeometryNodeObjectInfo', pr, out='Geometry'), 'Rotation': rot, 'Scale': (size,) * 3})); return o
