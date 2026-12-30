"""Look helpers on top of kit.py (Blender 5.2, EEVEE): from study_light_kit import *   (call after kit.start())"""
from kit import *
def srgb(h):
    """'#RRGGBB' as seen in a paint program -> linear floats for every colour input"""
    h = h.lstrip('#'); return tuple((c / 12.92 if c <= .04045 else ((c + .055) / 1.055) ** 2.4) for c in (int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)))
def contact(dist=4, bounce=False):
    """contact darkening (screen space); bounce=True lets bright and glowing things colour their neighbours; dist in metres, about 4 block sizes"""
    e = bpy.context.scene.eevee; e.use_raytracing = True; e.ray_tracing_options.trace_max_roughness = .3; e.fast_gi_method = 'GLOBAL_ILLUMINATION' if bounce else 'AMBIENT_OCCLUSION_ONLY'; e.fast_gi_distance = 0 if bounce else dist
def round_normals(me):
    """bevelled boxes: big faces stay flat, bevels shade as one round edge that catches a highlight; no extra geometry"""
    me.update(); big = {}
    for p in me.polygons:
        for v in p.vertices:
            if p.area > big.get(v, (0,))[0]: big[v] = (p.area, tuple(p.normal))
    for p in me.polygons: p.use_smooth = True
    me.normals_split_custom_set_from_vertices([big[i][1] if i in big else (0, 0, 1) for i in range(len(me.vertices))])
def ombre(pool, stops, axis=2, lo=0, hi=7, jitter=.08, frame=0):
    """colour a Pool by position (call before build): thousands of pieces read as one designed object"""
    r = np.random.default_rng(1); q = np.clip((pool.P[frame, :, axis] - lo) / (hi - lo) + r.normal(size=pool.n) * jitter, 0, 1) * (len(stops) - 1); i = np.minimum(q.astype(int), len(stops) - 2); S = np.array([srgb(c) for c in stops]); f = (q - i)[:, None]; pool.col[:, :3] = S[i] * (1 - f) + S[i + 1] * f
def _mix(g, fac, a, c, how='MIX'): return g('ShaderNodeMix', data_type='RGBA', blend_type=how, clamp_factor=True, ins={0: fac, 6: a, 7: c}, out=2)
def _ss(g, v, a, c, x=0., y=1.): return g('ShaderNodeMapRange', interpolation_type='SMOOTHSTEP', ins={'Value': v, 'From Min': a, 'From Max': c, 'To Min': x, 'To Max': y})
def toy(name, attr=True, color=(.8, .8, .8), rough=.35, edge=.22, grad=.45, height=8., shade='#5B3FA8'):
    """premium toy plastic for unit boxes: edge = lighter bevels, grad = tinted darkening towards the floor over `height` metres"""
    m = mat(name, color, rough, attr=attr, coat=.15); t = m.node_tree; g = G(t); b = t.nodes['Principled BSDF']; b.inputs['Coat Roughness'].default_value = .12
    c = b.inputs['Base Color'].links[0].from_socket if attr else (*color, 1)
    if grad: z = g('ShaderNodeSeparateXYZ', g('ShaderNodeNewGeometry', out='Position'), out=2); c = _mix(g, _ss(g, z, 0., height, grad, 0.), c, _mix(g, 1., c, (*srgb(shade), 1), 'MULTIPLY'))
    if edge:
        q = g('ShaderNodeSeparateXYZ', g.vm('ABSOLUTE', g('ShaderNodeTexCoord', out='Object')), out=None); x, y, z = q.outputs[:3]
        mid = g.m('SUBTRACT', g.m('ADD', g.m('ADD', x, y), z), g.m('ADD', g.m('MAXIMUM', g.m('MAXIMUM', x, y), z), g.m('MINIMUM', g.m('MINIMUM', x, y), z)))      # second largest |coordinate| is near .5 only along edges
        c = _mix(g, g.m('MULTIPLY', _ss(g, mid, .40, .47), edge), c, _mix(g, .55, c, (1, 1, 1, 1)))
    if not isinstance(c, tuple): t.links.new(c, b.inputs['Base Color'])
    return m
def glow_share(m, strength=1.15, share=.14, body='#5A4CA8'):
    """turns `share` of the instances of an attr material into lamps of their own colour; sides are dimmer than tops, otherwise a lit block turns into a flat patch"""
    t = m.node_tree; g = G(t); b = t.nodes['Principled BSDF']; at = lambda n, o: g('ShaderNodeAttribute', attribute_type='INSTANCER', attribute_name=n, out=o); on = g.m('LESS_THAN', at('rnd', 'Fac'), share); t.links.new(at('col', 'Color'), b.inputs['Emission Color']); up = g('ShaderNodeSeparateXYZ', g('ShaderNodeNewGeometry', out='Normal'), out=2); t.links.new(g.m('MULTIPLY', on, g.m('MULTIPLY', _ss(g, up, -.4, 1., .72, 1.1), strength)), b.inputs['Emission Strength']); t.links.new(_mix(g, on, (*srgb(body), 1), (0, 0, 0, 1)), b.inputs['Base Color']); return m
def pool_floor(name, inner, outer, r0=8, r1=34, center=(0, 5), rough=.6, melt=1.6):
    """floor with a pool of light: inner -> outer colour between r0 and r1; from r1 to r1*melt it dissolves into pure `outer`. Use the same colour for the sky bottom and there is no horizon line"""
    m = mat(name, inner, rough); t = m.node_tree; g = G(t); b = t.nodes['Principled BSDF']; d = g.vm('LENGTH', g.vm('MULTIPLY', g.vm('SUBTRACT', g('ShaderNodeNewGeometry', out='Position'), (*center, 0)), (1, 1, 0)), out='Value')
    t.links.new(_mix(g, _ss(g, d, r0, r1), (*inner, 1), (*outer, 1)), b.inputs['Base Color'])
    if melt: t.links.new(g('ShaderNodeMixShader', _ss(g, d, r1 * .8, r1 * melt), b.outputs[0], g('ShaderNodeEmission', (*outer, 1), 1.0)), t.nodes['Material Output'].inputs['Surface'])
    return m
def bloom(threshold=1.0, strength=.35, size=.55, saturation=1.2):
    """HDR bloom before the view transform: glow keeps its own hue (the bloom in post.encode only sees 8-bit near-whites). Use encode(bloom=0) with it"""
    s = bpy.context.scene; t = bpy.data.node_groups.new('bloom', 'CompositorNodeTree'); t.interface.new_socket('Image', in_out='OUTPUT', socket_type='NodeSocketColor'); s.compositing_node_group = t; g = G(t); q = t.nodes.new('CompositorNodeGlare')
    for k, v in {'Type': 'Bloom', 'Quality': 'Medium', 'Threshold': threshold, 'Smoothness': .3, 'Strength': strength, 'Size': size, 'Saturation': saturation, 'Maximum': 12., 'Clamp': True}.items(): q.inputs[k].default_value = v
    t.links.new(g('CompositorNodeRLayers', out='Image'), q.inputs['Image']); t.links.new(q.outputs['Image'], t.nodes.new('NodeGroupOutput').inputs[0]); s.render.compositor_device = 'GPU'
def fog_box(name, color, dens=.003, size=(60, 60, 26), loc=(0, 5, 13), aniso=.35, near=10, far=90):
    """bounded haze for light shafts; near/far = camera distances that matter"""
    m = bpy.data.materials.new(name); m.use_nodes = True; t = m.node_tree; t.nodes.clear(); g = G(t); v = g('ShaderNodeVolumeScatter', (*color, 1), dens, ins={'Anisotropy': aniso}); t.links.new(v, t.nodes.new('ShaderNodeOutputMaterial').inputs['Volume']); o = obj(name, mesh(name, [('box', size, (0, 0, 0), m)]), loc, col='FX'); e = bpy.context.scene.eevee; e.use_volume_custom_range = True; e.volumetric_start = near; e.volumetric_end = far; return o
def focus(cam, point, dist, blur=.008, lens=30):
    """depth of field that follows `point` while the camera moves; dist = usual camera distance, blur = blur of the far background as a fraction of the frame height"""
    d = cam.data; e = obj('focus', None, point, col='LIGHT_CAMERA'); d.dof.use_dof = True; d.dof.focus_object = e; d.dof.aperture_fstop = lens / 1000 * lens / 36 / (blur * dist); return e
def spot(loc, target, energy, color, size=.55, soft=.3): l = bpy.data.lights.new('spot', 'SPOT'); l.energy = energy; l.spot_size = size; l.color = color; l.shadow_soft_size = soft; o = obj('spot', l, loc, col='LIGHT_CAMERA'); o.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler(); return o
def rim(energy, rot, color, spec=.15, angle=.1):
    """back light for edges: no shadow (free) and almost no specular, otherwise it burns white patches into glossy floors and block tops"""
    o = sun(energy, rot, color, angle); o.data.use_shadow = False; o.data.specular_factor = spec; return o
