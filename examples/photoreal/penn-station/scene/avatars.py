"""Extract bind-space attributes and compact the facial and finger weights into parent joints."""

import bpy, numpy as np
from pathlib import Path
from PIL import Image, ImageEnhance

raw = Path("assets")
cache = Path("generated/cast")
cache.mkdir(exist_ok=True)
C = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])
for f in sorted(raw.glob("*.fbx")):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=str(f.resolve()))
    code = f.stem[: len(f.stem) // 2]
    rig = next(o for o in bpy.context.scene.objects if o.type == "ARMATURE")
    obj = max(
        [o for o in bpy.context.scene.objects if o.type == "MESH"], key=lambda o: len(o.data.vertices)
    )
    mesh = obj.data
    mesh.calc_loop_triangles()
    joint = ["Pelvis", "Spine", "Spine1", "Spine2", "Neck", "Head"] + [
        side + " " + kind
        for side in ["L", "R"]
        for kind in ["UpperArm", "Forearm", "Hand", "Thigh", "Calf", "Foot"]
    ]
    bones = {b.name.split(" ", 1)[-1]: b for b in rig.data.bones}
    print(code, len(mesh.vertices), [m.name for m in mesh.materials], flush=True)
    joints = np.array([C @ np.array(rig.matrix_world @ bones[k].head_local) for k in joint])
    group = {}
    for g in obj.vertex_groups:
        bone = rig.data.bones.get(g.name)
        while bone and bone.name.split(" ", 1)[-1] not in joint:
            bone = bone.parent
        group[g.index] = joint.index(bone.name.split(" ", 1)[-1]) if bone else 0
    W = np.zeros((len(mesh.vertices), len(joint)))
    for v in mesh.vertices:
        for g in v.groups:
            W[v.index, group[g.group]] += g.weight
    ids = np.argsort(-W, axis=1)[:, :4]
    weights = np.take_along_axis(W, ids, axis=1)
    weights[weights.sum(1) == 0, 0] = 1
    weights /= weights.sum(1)[:, None]
    pos = np.array([C @ np.array(obj.matrix_world @ v.co) for v in mesh.vertices])
    normal = np.array([C @ np.array(obj.matrix_world.to_3x3() @ v.normal) for v in mesh.vertices])
    normal /= np.maximum(np.linalg.norm(normal, axis=1)[:, None], 0.00001)
    atlas = Image.new("RGB", (1024, 1536))
    tri = []
    uv = []
    for i, m in enumerate(mesh.materials):
        kind = next((k for k in ("body", "head", "opacity") if k in m.name.lower()), None)
        if kind is None:
            continue
        path = next(raw.glob(code + "_*" + kind + "_color.tga"), None)
        if path is None:
            continue
        im = Image.open(path).convert("RGBA")
        if kind == "opacity":
            continue
        if kind == "body":
            im = ImageEnhance.Color(im).enhance(0.56)
            atlas.paste(im.resize((1024, 1024)), (0, 0))
        else:
            atlas.paste(im.resize((1024, 512)), (0, 1024))
        for t in mesh.loop_triangles:
            if t.material_index != i:
                continue
            for li in t.loops:
                u, v = mesh.uv_layers.active.data[li].uv
                tri.append(mesh.loops[li].vertex_index)
                uv.append((u % 1, (1 - v % 1) * 2 / 3 if kind == "body" else 1 - v % 1 / 3))
    atlas.save(cache / (code + ".jpg"), quality=95)
    unique, index = np.unique(np.column_stack([tri, uv]), axis=0, return_inverse=True)
    vi = unique[:, 0].astype(int)
    np.savez(
        cache / (code + ".npz"),
        rest=joints,
        P=pos[vi],
        N=normal[vi],
        J=ids[vi],
        W=weights[vi],
        UV=unique[:, 1:],
        I=index.ravel(),
    )
