import mujoco as mj
import numpy as np


def mat(m, i):
    k = m.geom_matid[i]
    rgba = m.geom_rgba[i]
    if k >= 0 and np.allclose(rgba, [0.5, 0.5, 0.5, 1]):
        return m.mat_rgba[k]
    return rgba


def visible(m):
    return [i for i in range(m.ngeom) if m.geom_group[i] <= 2 and mat(m, i)[3] > 0.05]


def arm(m, i):
    n = m.body(m.geom_bodyid[i]).name
    return n.startswith(("robot0_link", "gripper0_")) and n != "robot0_link0"


def task_labels(m):
    """Group rigid parts by articulated object, keeping drawers and grippers separate."""
    roots = m.body_rootid
    labels = np.where(np.isin(roots, roots[m.jnt_bodyid]), roots, 0)
    for i in range(1, m.nbody):
        name = m.body(i).name.lower()
        parent = m.body_parentid[i]
        if name.startswith("gripper"):
            labels[i] = labels[parent] if m.body(parent).name.lower().startswith("gripper") else i
        elif m.body(roots[i]).name.lower().startswith("robot"):
            labels[i] = 0
        elif m.body_jntnum[i] and m.jnt_type[m.body_jntadr[i]] == mj.mjtJoint.mjJNT_SLIDE.value:
            labels[i] = i
        elif parent:
            labels[i] = labels[parent]
    return labels


def geometry(m, i, *, creases=False):
    k = m.geom_dataid[i]
    if m.geom_type[i] == mj.mjtGeom.mjGEOM_BOX:
        mid = m.geom_matid[i]
        uniform = mid >= 0 and m.mat_texuniform[mid]
        v = []
        n = []
        tex = []
        f = []
        for a in range(3):
            b, c = (a + 1) % 3, (a + 2) % 3
            for sign in [1, -1]:
                start = len(v)
                for x, y in [(-1, -1), (1, -1), (1, 1), (-1, 1)]:
                    p = np.zeros(3)
                    p[a] = sign
                    p[b] = x
                    p[c] = y * sign
                    v.append(p * m.geom_size[i])
                    n.append(np.eye(3)[a] * sign)
                    # Uniform tiling uses metres along each face, just like a plane.
                    tex.append(v[-1][[b, c]] if uniform else [0.5 + 0.5 * x, 0.5 + 0.5 * y * sign])
                f.extend([[start, start + 1, start + 2], [start, start + 2, start + 3]])
        return np.array(v), np.array(n), np.array(tex), np.array(f)
    if m.geom_type[i] != mj.mjtGeom.mjGEOM_MESH:
        return None
    lo = m.mesh_faceadr[k]
    sl = slice(lo, lo + m.mesh_facenum[k])
    v = m.mesh_vert[m.mesh_vertadr[k] + m.mesh_face[sl]]
    n = m.mesh_normal[m.mesh_normaladr[k] + m.mesh_facenormal[sl]]
    uv = (
        m.mesh_texcoord[m.mesh_texcoordadr[k] + m.mesh_facetexcoord[sl]]
        if m.mesh_texcoordadr[k] >= 0
        else np.zeros((*v.shape[:2], 2))
    )
    # Match MuJoCo mesh creases where a smoothed corner diverges from its face.
    if creases and m.mesh_texcoordadr[k] < 0:
        a, b, c = v.transpose(1, 0, 2)
        face = np.cross(b - a, c - a)
        face /= np.maximum(np.linalg.norm(face, axis=1, keepdims=True), 1e-20)
        n = np.where((n * face[:, None]).sum(2, keepdims=True) < 0.8, face[:, None], n)
    # Exact seam-aware deduplication. No vertex removal or simplification.
    q = np.concatenate([v, n, uv], axis=-1).reshape(-1, 8)
    uniq, idx = np.unique(q, axis=0, return_inverse=True)
    return uniq[:, :3], uniq[:, 3:6], uniq[:, 6:], idx.reshape(-1, 3)


def primitive(m, i):
    # Compare integer values: MuJoCo 4 enums and NumPy scalars compare asymmetrically.
    kind = mj.mjtGeom(int(m.geom_type[i]))
    size = m.geom_size[i]
    if kind == mj.mjtGeom.mjGEOM_PLANE:
        # MuJoCo uses zero half-size for an unbounded axis. Bound only those axes
        # for rasterization, keeping the local plane at z=0 (size[2] is grid spacing).
        extent = np.where(size[:2] > 0, size[:2], 2 * m.stat.extent)
        xy = np.array([[-1.0, -1], [1.0, -1], [1.0, 1], [-1.0, 1]])
        p = np.column_stack((xy * extent, np.zeros(4)))
        uv = (xy + 1) / 2
        mid = m.geom_matid[i]
        if mid >= 0:
            if m.mat_texuniform[mid]:
                uv = p[:, :2]
            uv = uv * m.mat_texrepeat[mid]
        return p, np.tile([0.0, 0.0, 1.0], (4, 1)), uv, np.array([[0, 1, 2], [0, 2, 3]])

    # Sample a meridian and revolve it around local Z. Duplicate the UV seam.
    r, h, _ = size
    if kind == mj.mjtGeom.mjGEOM_CYLINDER:
        rho = np.array([0, r, r, 0])
        z = np.array([-h, -h, h, h])
        nr, nz = np.array([0, 1, 1, 0]), np.array([-1, 0, 0, 1])
        scale = np.ones(3)
    elif kind in (mj.mjtGeom.mjGEOM_SPHERE, mj.mjtGeom.mjGEOM_CAPSULE, mj.mjtGeom.mjGEOM_ELLIPSOID):
        t = np.linspace(-np.pi / 2, np.pi / 2, 25)
        scale = size if kind == mj.mjtGeom.mjGEOM_ELLIPSOID else np.full(3, r)
        capsule = kind == mj.mjtGeom.mjGEOM_CAPSULE
        if capsule:
            t = np.insert(t, len(t) // 2, 0.0)
        nr, nz = np.cos(t), np.sin(t)
        rho, z = nr, nz
        if capsule:
            z = z + np.repeat([-h / r, h / r], len(t) // 2)
    else:
        raise ValueError(f"Unsupported geom {i}: {kind}")

    u = np.linspace(0, 1, 49)
    a = 2 * np.pi * u

    def revolve(radius, height):
        return np.column_stack(
            (
                np.outer(radius, np.cos(a)).ravel(),
                np.outer(radius, np.sin(a)).ravel(),
                np.repeat(height, len(u)),
            )
        )

    p = revolve(rho, z) * scale
    n = revolve(nr, nz) / scale
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    uv = np.stack(np.meshgrid(u, np.linspace(0, 1, len(z))), axis=-1).reshape(-1, 2)
    k = np.arange(len(p)).reshape(len(z), len(u))[:-1, :-1].reshape(-1, 1, 1)
    stride = len(u)
    f = k + np.array([[0, 1, stride + 1], [0, stride + 1, stride]])
    return p, n, uv, f.reshape(-1, 3)


def caster(body, v, n, c, f):
    # Light-only proxy. Cluster within each geom below the light's world-space penumbra.
    if len(f) > 96:
        cell = min(1.9, np.ptp(v, axis=0).max() / 6)
        if cell > 0:
            _, idx = np.unique(np.rint(v / cell).astype("i"), axis=0, return_inverse=True)
            idx = idx.ravel()
            tri = idx[f]
            i, j, k = tri.T
            tri = tri[(i != j) & (i != k) & (j != k)]
            if len(tri) > 8:
                v = np.column_stack([np.bincount(idx, x) for x in v.T]) / np.bincount(idx)[:, None]
                f = tri
    attr = np.zeros((len(v), 4))
    attr[:, 3] = -1
    return body, v, np.zeros_like(v), attr, f


def texture_id(m, mid):
    if mid < 0:
        return -1
    for role in (mj.mjtTextureRole.mjTEXROLE_RGB, mj.mjtTextureRole.mjTEXROLE_RGBA):
        tid = int(m.mat_texid[mid, int(role)])
        if tid >= 0:
            return tid
    return -1


def pixels(m, tid):
    h, w, ch = map(int, (m.tex_height[tid], m.tex_width[tid], m.tex_nchannel[tid]))
    start = int(m.tex_adr[tid])
    data = m.tex_data[start : start + h * w * ch].reshape(h, w, ch)
    return data[:, :, :3].copy() if ch >= 3 else np.repeat(data[:, :, :1], 3, -1)


def surface(m, i, mid, tid, page, ident, authored, robot):
    # Material slots and texture pages have different lifetimes. Never merge two
    # surfaces merely because they sample the same image or share an RGB value.
    rgb = mat(m, i)[:3].clip(0, 1) ** 2
    spec, shine, emission, rough, metal = 0.5, 0.5, 0.0, -1.0, -1.0
    name = ""
    if mid >= 0:
        spec, shine, emission = m.mat_specular[mid], m.mat_shininess[mid], m.mat_emission[mid]
        rough, metal = m.mat_roughness[mid], m.mat_metallic[mid]
        name = m.material(mid).name.lower()
    if authored:
        power = 128 * shine
        if rough >= 0 or metal >= 0:
            # Match a Phong highlight to the width of the authored roughness lobe.
            r = max(0.1, float(rough)) if rough >= 0 else 0.6
            power = np.clip(2 / r**4 - 2, 1, 1024)
            spec = 0.04 + 0.96 * max(0.0, metal)
        return (spec, power, 0, *rgb, page, ident, emission, 1 - max(0.0, metal))

    # Older imports use -1 for missing PBR factors. Zero and one are valid.
    texture = m.texture(tid).name.lower() if tid >= 0 else name
    metallic = any(
        word in name or word in texture for word in ("metal", "steel", "chrome", "handle", "faucet")
    )
    stone = texture.startswith("counter/")
    tile = texture.startswith("wall_") and "backing" not in texture
    if rough < 0 and shine != 0.5:
        # T4 GGX conversion for an explicit non-default MuJoCo shininess.
        rough = (2 / (2 + 128 * np.clip(shine, 0, 1))) ** 0.25
    if rough < 0:
        if robot:
            rough = 0.31 if rgb[0] > 0.75**2 else 0.43
        elif metallic:
            rough = 0.28
        elif stone or tile:
            rough = 0.33 if stone else 0.47
        else:
            rough = 0.42 if "cabinet" in texture else 0.61
    if metal < 0:
        metal = 0.86 if metallic else 0.0
    if robot:
        rgb *= 0.82
    return (rough, metal, 1 if stone else 2 if tile else 0, *rgb, page, ident, emission, 1)


def cube_uv(m, i, v, f):
    """T4 cube projection. Duplicate only vertices shared across cube faces."""
    size = m.geom_size[i]
    uniform = m.mat_texuniform[m.geom_matid[i]]
    if m.geom_type[i] == mj.mjtGeom.mjGEOM_MESH:
        d = v * size if uniform else v
    else:
        d = v if uniform else v / np.where(size > 0, size, size[0] or 1.0)
    center = d[f].mean(1)
    axis = np.abs(center).argmax(1)
    face = 2 * axis + (center[np.arange(len(f)), axis] < 0)
    keys, indices = np.unique(f * 6 + face[:, None], return_inverse=True)
    vertex, face = np.divmod(keys, 6)
    # OpenGL order +X, -X, +Y, -Y, +Z, -Z. Signed one-based coordinate axes.
    coords = np.array([[-3, -2], [3, -2], [1, 3], [1, -3], [1, -2], [-1, -2]])[face]
    uv = d[vertex[:, None], np.abs(coords) - 1] * np.sign(coords)
    scale = np.maximum(np.abs(d[vertex, face // 2]), 1e-8)
    # Inset half a texel to prevent bilinear wrap at the edge of a page.
    edge = 0.5 / 1024
    uv = (0.5 + 0.5 * uv / scale[:, None]).clip(edge, 1 - edge)
    return vertex, indices.reshape(-1, 3), uv, face


def build(m, indexed=False, fusion=False, lookup=None, *, shadows=True, authored=False, creases=False):
    from .strip import Scene

    empty = (0.6, 0.0, 0, 0, 0, 0, 0, -1, 0, 1)
    room_slots, arm_slots = [empty], [empty]
    textured, robot = [], []
    pages, texmap = [], {}
    original = 0
    for i in visible(m):
        g = geometry(m, i, creases=creases)
        if g is None:
            g = primitive(m, i)
        elif m.geom_type[i] == mj.mjtGeom.mjGEOM_MESH:
            original += int(m.mesh_facenum[m.geom_dataid[i]])
        v, n, uv, f = g
        mid = m.geom_matid[i]
        tid = texture_id(m, mid)
        cube = tid >= 0 and m.tex_type[tid] == mj.mjtTexture.mjTEXTURE_CUBE
        if cube:
            vertex, f, uv, face = cube_uv(m, i, v, f)
            v, n = v[vertex], n[vertex]
        rot = np.empty(9)
        mj.mju_quat2Mat(rot, m.geom_quat[i])
        rot = rot.reshape(3, 3)
        body = int(m.geom_bodyid[i])
        v = (v @ rot.T + m.geom_pos[i]) * [-100, 100, 100]
        n = (n @ rot.T) * [-1, 1, 1]
        ident = body if indexed == "body" else i
        if tid >= 0 and tid not in texmap:
            image = pixels(m, tid)
            count = 6 if cube and len(image) == 6 * image.shape[1] else 1
            texmap[tid] = np.arange(count) + len(pages) + 1
            pages.extend(np.split(image, count))
        is_arm = arm(m, i) and tid < 0
        slots = arm_slots if is_arm else room_slots
        slot = len(slots)
        for page in texmap.get(tid, (0,)):
            slots.append(surface(m, i, mid, tid, page, ident, authored, is_arm))
        if is_arm:
            c = np.tile([0, 0, 0, slot], (len(v), 1))
            robot.append((body, v, n, c, f))
        else:
            if not cube and m.geom_type[i] == mj.mjtGeom.mjGEOM_BOX and mid >= 0:
                if authored:
                    uv[:, 1] = (0 if m.mat_texuniform[mid] else 1) - uv[:, 1]
                uv = uv * m.mat_texrepeat[mid]
            room = slot + face if cube and len(texmap[tid]) == 6 else np.full(len(v), slot)
            c = np.column_stack([uv, room, np.full(len(v), -1.0)])
            textured.append((body, v, n, c, f))
        if lookup is not None:
            lookup[id(robot[-1] if is_arm else textured[-1])] = i
    moving = fixed = None
    if shadows:
        moving = [caster(*part) for part in robot + textured if m.body_treeid[part[0]] >= 0]
        fixed = [part for part in textured if m.body_treeid[part[0]] < 0]
    print(
        "original mesh triangles",
        original,
        "visual geometries",
        len(robot) + len(textured),
        "textures",
        len(pages),
    )
    return (
        robot if fusion else Scene(robot),
        textured if fusion else Scene(textured),
        pages,
        room_slots,
        arm_slots,
        Scene(moving) if moving else None,
        Scene(fixed) if fixed else None,
    )
