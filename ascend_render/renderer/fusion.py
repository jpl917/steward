"""Batched T2 visibility with original SpatialRT material attributes."""

import os
import sys
from pathlib import Path

import numpy as np
import torch

from . import DEFAULT_NEAR_CM, ROOT
from .lighting import unit
from .strip import dev

sys.path.insert(0, str(ROOT.parent / "steward/npu/ascendsim/common/npu_ascriptor_t2/src_tree/src"))
from proxy2real_render.ascrip_kernels.stage02_chunk_cull.reference import chunk_spheres
from proxy2real_render.custom_op.batch import DeviceBatchFrame


def attributes(v, f, attr, body, slot, bary=False):
    # Affine interpolation in body space. P comes from the visible depth along each ray.
    a, b, c = v[f].transpose(1, 0, 2)
    u, w = b - a, c - a
    n = np.cross(u, w)
    inv = 1.0 / np.maximum((n * n).sum(1, keepdims=True), 1e-26)
    du, dw = np.cross(w, n) * inv, np.cross(n, u) * inv
    p, q, r = attr[f].transpose(1, 0, 2)
    mat = (q - p)[:, :, None] * du[:, None] + (r - p)[:, :, None] * dw[:, None]
    out = np.zeros((len(f), 24), np.float32)
    out[:, :15] = mat.reshape(-1, 15)
    out[:, 15:20] = p - np.einsum("ijk,ik->ij", mat, a)
    if bary:
        # Untextured directional rigs can use the UV lanes for barycentric weights.
        out[:, :6] = np.column_stack((du, dw))
        out[:, 15:17] = -np.column_stack(((du * a).sum(1), (dw * a).sum(1)))
    out[:, 20] = body
    out[:, 21] = slot
    return out


def morton(v, f):
    centers = v[f].mean(1)
    xyz = ((centers - centers.min(0)) * (1023 / np.maximum(np.ptp(centers, axis=0), 1e-12))).astype(np.uint32)
    xyz = (xyz | (xyz << 16)) & 0x030000FF
    xyz = (xyz | (xyz << 8)) & 0x0300F00F
    xyz = (xyz | (xyz << 4)) & 0x030C30C3
    xyz = (xyz | (xyz << 2)) & 0x09249249
    x, y, z = xyz.T
    return f[np.argsort(x | (y << 1) | (z << 2), kind="stable")]


class T2:
    def __init__(self, parts, size, cams, m, *, ids=None, flat=None, reflectivity=None, suns=None):
        self.size = size
        self.ids = ids or sorted({g[0] for g in parts})
        verts, faces, owners, attrs = [], [], [], []
        self.suns = suns
        corners, indices = [], []
        total = count = 0
        for i, part in enumerate(parts):
            body, v, n, c, f = part
            k = self.ids.index(body)
            per_face = flat is not None and np.ndim(flat[i]) == 2
            if len(f) > 64 and not per_face:
                f = morton(v, f)
            if per_face:
                attrs.append(flat[i])
            elif flat is not None:
                attrs.append(np.broadcast_to(np.float32(flat[i]), (len(f), len(flat[i]))))
            else:
                slot = c[0, 3]
                values = np.column_stack((c[:, :2], n))
                a = attributes(v, f, values, k, -slot if slot > 0 else c[f[:, 0], 2], suns is not None)
                a[:, 22] = (reflectivity or {}).get(id(part), 0.0)
                if suns is not None:
                    corners.append(np.column_stack((v, n, np.full(len(v), k))))
                    indices.append(f + count)
                    count += len(v)
                attrs.append(a)
            vv, ix = np.unique(v, axis=0, return_inverse=True)
            # Pack vertices in first-use order for the projector's 64-face reads.
            ix = ix.ravel()[f]
            order, first, ix = np.unique(ix, return_index=True, return_inverse=True)
            rank = np.argsort(first)
            vv = vv[order[rank]]
            verts.append(vv)
            owners.append(np.full(len(vv), k, np.int64))
            faces.append(np.argsort(rank)[ix].reshape(f.shape) + total)
            total += len(vv)
        if suns is not None:
            self.vertices = dev(np.vstack(corners).astype("f"))
            self.indices = dev(np.vstack(indices).astype("i").ravel())
        self.table = dev(np.vstack([*attrs, np.zeros((1, attrs[0].shape[1]), np.float32)]))
        # Many adjacent rays hit the same countertop triangle. Stripe reads across
        # identical table copies to avoid serializing a hot HBM address on 910B3.
        self.miss = len(self.table) - 1
        budget, limit = (64, 32) if flat is not None else (640, 16)
        copies = max(1, min(limit, (budget << 20) // (4 * self.table.numel())))
        if suns is not None:
            # Limit replicated per-view highlight rows to 96 MiB when possible.
            copies = min(copies, max(1, (96 << 20) // (64 * len(cams) * len(self.table))))
        pixels = len(cams) * size * size
        self.offset = (torch.arange(pixels, dtype=torch.int32, device=self.table.device) % copies) * len(
            self.table
        )
        self.copies = copies
        self.table = self.table.repeat(copies, 1)
        V = dev(np.float32(np.vstack(verts)))
        F = dev(np.int64(np.vstack(faces)))
        ids = dev(np.concatenate(owners))
        cc, cr, cent = chunk_spheres(V, F, ids)
        self.scene = {
            "V": V,
            "Fg": F,
            "vobj": ids,
            "cc": cc.contiguous(),
            "cr": cr.contiguous(),
            "cent": cent.contiguous(),
            "ex": torch.zeros(len(F), device=V.device, dtype=torch.int8),
        }
        f = 0.5 * size / np.tan(np.deg2rad(0.5 * m.cam_fovy[cams]))
        near = getattr(m, "near_cm", DEFAULT_NEAR_CM)
        self.intrinsic = dev(np.float32([[a, a, size * 0.5, size * 0.5, near, 1.0, size, size] for a in f]))
        self.cams = cams
        self.capacity = [131072, 131072, 65536]
        self.status = torch.empty((len(cams), 1, 8), dtype=torch.int32, pin_memory=True)
        self.batch = None

    def matrices(self, d, *, sites=False):
        b = self.ids
        rot, pos = (d.site_xmat, d.site_xpos) if sites else (d.xmat, d.xpos)
        p = np.zeros((len(b) + len(self.cams), 4, 4), np.float32)
        p[:, 3, 3] = 1
        flip = np.array([-1, 1, 1])
        p[: len(b), :3, :3] = rot[b].reshape(-1, 3, 3) * flip[:, None] * flip
        p[: len(b), :3, 3] = pos[b] * flip * 100
        p[len(b) :, :3, :3] = d.cam_xmat[self.cams].reshape(-1, 3, 3) * flip[:, None] * [1, -1, -1]
        p[len(b) :, :3, 3] = d.cam_xpos[self.cams] * flip * 100
        return p.reshape(-1, 16)

    def bind(self, p):
        self.close()
        vendor = Path(os.environ.get("STEWARD_NPU_TEX_VENDOR", ROOT / "build/t2/custom_op/vendors/customize"))
        if not (vendor / "op_api/lib/libcust_opapi.so").is_file():
            raise RuntimeError("Build T2 and source the vendor environment. See README.md.")
        self.batch = DeviceBatchFrame(
            self.scene,
            p[: len(self.ids)],
            p[len(self.ids) :],
            self.intrinsic,
            p.new_zeros((len(self.cams), 2 * self.size + 2)),
            p.new_zeros(8),
            width=self.size,
            height=self.size,
            slot_capacity=self.capacity[0],
            entry_capacity=self.capacity[1],
            packet_capacity=self.capacity[2],
            vendor=vendor,
            cann_path=os.environ["ASCEND_TOOLKIT_HOME"],
            skip_color=True,
        )

    def grow(self):
        # Status is available after graph completion. Re-record the same input if capacity ran out.
        status = self.status.numpy()[:, 0]
        required = status[:, :3].max(0)
        if (required > self.capacity).any():
            self.capacity = [
                max(old, 1 << (int(n) - 1).bit_length()) for old, n in zip(self.capacity, required)
            ]
            return True
        if status[:, 4:6].any():
            raise RuntimeError(status)
        return False

    def close(self):
        if self.batch is not None:
            self.batch.close()
            self.batch = None

    def _hits(self, p, camera=None, crop=None):
        b = self.batch
        # Use the upstream batch's bound buffers and operations. launch() would read back
        # status mid-graph, so defer that synchronization until Cameras.finish().
        b._in_poses.copy_(p[: len(self.ids)])
        b._in_wfc.copy_(p[len(self.ids) :] if camera is None else camera)
        ops = b._ops
        if crop is not None:
            # Only the chunk frustum uses the crop. Projection still uses the full image.
            b._in_cameras.copy_(crop)
            for op in ops[:2]:
                op.launch()
            b._in_cameras.copy_(self.intrinsic)
            ops = ops[2:]
        for op in ops:
            op.launch()
        s = self.size
        tri = b.triangle.reshape(-1).clamp(0, self.miss) + self.offset
        z = b.depth.int().view(torch.float32).view(-1, 1, s, s)
        return tri, z

    def flat_draw(self, p, camera=None, crop=None):
        tri, z = self._hits(p, camera, crop)
        attr = (
            self.table.index_select(0, tri).T.contiguous().view(self.table.shape[1], -1, self.size, self.size)
        )
        return attr.transpose(0, 1), z

    def highlights(self, p, eye, ray, face, u, v):
        """Interpolate the headlight and three directional lobes from the original corners."""

        verts = self.vertices
        pose = p.index_select(0, verts[:, 6].int()).view(-1, 4, 4)[:, :3]

        def world(a):
            return (pose[:, :, :3] * a[:, None]).sum(2).T[None, :, :, None]

        pos = world(verts[:, :3]) + pose[:, :, 3].T[None, :, :, None]
        n = unit(world(verts[:, 3:6]))
        view = unit(eye - pos)
        head = -0.5 * (ray[:, :, :1, :1] + ray[:, :, -1:, -1:])
        lights = self.suns[6:24].view(3, 6)[:, :3].T[None, :, None, :]
        ld = torch.cat((head, lights.expand(len(eye), -1, -1, -1)), 3)
        h = unit(view + ld)
        shine = torch.where((n * ld).sum(1) > 0, (n * h).sum(1).clamp(0, 1).pow(64), 0.0)
        # One aligned row per face, plus a zero row for misses. Reuse the striped hit indices.
        values = shine.index_select(1, self.indices).reshape(len(eye), self.miss, 12)
        values = torch.nn.functional.pad(values, (0, 4, 0, 1))
        values = values.repeat(1, self.copies, 1).reshape(-1, 16)
        if len(eye) > 1:
            camera = torch.arange(len(eye), device=p.device, dtype=torch.int32)
            face = face.view(len(eye), -1) + camera[:, None] * len(self.table)
        data = values.index_select(0, face.flatten()).T.contiguous().view(16, *u.shape)
        a, b, c, _ = data.split(4)
        return (a + (b - a) * u + (c - a) * v).transpose(0, 1).contiguous()

    def draw(self, p, eye, ray):
        tri, z = self._hits(p)
        s = self.size
        point = eye + ray * z.clamp_max(1600.0)
        a = self.table.index_select(0, tri).T.contiguous().view(24, -1, s, s)
        r = p.index_select(0, a[20].int().flatten()).T.contiguous().view(16, -1, s, s)
        x, y, z0 = [point[:, i] - r[i * 4 + 3] for i in range(3)]
        u, v, w = [r[i] * x + r[i + 4] * y + r[i + 8] * z0 for i in range(3)]
        su, sv, local_x, local_y, local_z = [
            a[i * 3] * u + a[i * 3 + 1] * v + a[i * 3 + 2] * w + a[i + 15] for i in range(5)
        ]
        nx, ny, nz = [r[i] * local_x + r[i + 1] * local_y + r[i + 2] * local_z for i in (0, 4, 8)]
        highlights = self.highlights(p, eye, ray, tri, su, sv) if self.suns is not None else None
        slot = a[21]
        arm = slot < 0
        depth = z[:, 0]
        fg = torch.stack((-4 * slot, ny, nz, torch.where(arm, depth, 1.0e10)), 1)
        room = torch.stack((su, sv, slot, torch.where(arm, 1.0e10, depth)), 1)
        return fg, room, (a[20], u, v, w), torch.stack((nx, ny, nz), 1), a[22], highlights
