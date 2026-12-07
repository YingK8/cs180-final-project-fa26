import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial.transform import Rotation

GRAVITY, FRICTION, DENSITY = 9.81, 0.6, 500.0
CORNER_SIGNS = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]])


def contacts_between(i, j, xyz, axes, half):
    pairs = np.arange(len(i))
    face_axes = np.concatenate([axes[i], axes[j]], 2)
    offset = xyz[j] - xyz[i]
    along = np.einsum('pk,pka->pa', offset, face_axes)
    reach = sum(
        (
            np.abs(np.einsum('pkb,pka->pba', axes[n], face_axes))
            * half[n][:, :, None]
        ).sum(1)
        for n in (i, j)
    )
    gap = np.abs(along) - reach
    best = gap.argmax(1)
    owner_is_j = best >= 3
    ref, other, axis = (
        np.where(owner_is_j, j, i),
        np.where(owner_is_j, i, j),
        best % 3,
    )
    sign = np.sign(along[pairs, best]) * np.where(owner_is_j, -1, 1)
    sign[sign == 0] = 1
    normal = axes[ref][pairs, :, axis] * sign[:, None]
    facing = np.einsum('pka,pk->pa', axes[other], normal)
    other_axis = np.abs(facing).argmax(1)
    other_sign = -np.sign(facing[pairs, other_axis])

    def face(body, face_axis, face_sign):
        half_side = lambda k: (
            axes[body][pairs, :, k] * half[body][pairs, k][:, None]
        )
        half_sides = np.stack(
            [half_side((face_axis + 1) % 3), half_side((face_axis + 2) % 3)], 1
        )
        return xyz[body] + half_side(face_axis) * face_sign[
            :, None
        ], half_sides

    center, half_sides = face(ref, axis, sign)
    other_center, other_half_sides = face(other, other_axis, other_sign)
    corners = other_center[:, None] + CORNER_SIGNS @ other_half_sides
    poly = (
        np.einsum('pck,psk->pcs', corners - center[:, None], half_sides)
        / (half_sides**2).sum(-1)[:, None]
    )

    edges = np.roll(poly, -1, 1) - poly
    points, valid = [poly], [(np.abs(poly) <= 1 + 1e-9).all(-1)]
    cross = lambda a, b: a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
    square = np.broadcast_to(CORNER_SIGNS.astype(float), poly.shape)
    sides = cross(edges[:, None], square[:, :, None] - poly[:, None])
    points.append(square)
    valid.append((sides >= -1e-9).all(-1) | (sides <= 1e-9).all(-1))
    square_edges = np.roll(square, -1, 1) - square
    for k in range(4):
        start, edge = square[:, k : k + 1], square_edges[:, k : k + 1]
        denominator = cross(edges, edge)
        safe = np.where(np.abs(denominator) < 1e-9, 1, denominator)
        t, s = (
            cross(start - poly, edge) / safe,
            cross(start - poly, edges) / safe,
        )
        points.append(poly + t[..., None] * edges)
        valid.append(
            (np.abs(denominator) >= 1e-9)
            & (t > 0)
            & (t < 1)
            & (s > 0)
            & (s < 1)
        )
    points, valid = np.concatenate(points, 1), np.concatenate(valid, 1)

    on_face = center[:, None] + points @ half_sides
    other_normal = axes[other][pairs, :, other_axis]
    tilt = (other_normal * normal).sum(-1)
    tilt = np.where(np.abs(tilt) < 1e-6, 1e-6, tilt)
    depth = ((on_face - other_center[:, None]) * other_normal[:, None]).sum(
        -1
    ) / tilt[:, None]
    p, q = np.nonzero(valid & (gap.max(1) < 0.001)[:, None] & (depth > -0.001))
    return (
        ref[p],
        other[p],
        normal[p],
        on_face[p, q] - normal[p] * depth[p, q][:, None] / 2,
        depth[p, q],
    )


def simulate(boxes, table_half_xy, seconds=2.0, dt=0.004, iterations=40):
    boxes = np.asarray(boxes, float)
    count = len(boxes)
    xyz = np.vstack([boxes[:, :3] + [0, 0, 0.0005], [0, 0, -0.02]])
    half = np.vstack([boxes[:, 3:6] / 2, [*table_half_xy, 0.02]])
    axes = Rotation.from_euler(
        'z', np.append(boxes[:, 7], 0)[:, None]
    ).as_matrix()
    start = xyz[:count].copy()

    mass = DENSITY * 8 * half.prod(1)
    inertia = mass[:, None] / 3 * ((half**2).sum(1, keepdims=True) - half**2)
    inverse_mass = np.append(1 / mass[:count], 0)  # the table does not move
    inverse_inertia = np.vstack([1 / inertia[:count], np.zeros(3)])
    velocity, spin = np.zeros((count + 1, 3)), np.zeros((count + 1, 3))
    first, second = np.triu_indices(count + 1, 1)

    for _ in range(int(seconds / dt)):
        velocity[:count, 2] -= GRAVITY * dt
        bound = (np.abs(axes) * half[:, None]).sum(2) + 0.001
        near = (
            np.abs(xyz[first] - xyz[second]) < bound[first] + bound[second]
        ).all(1)
        a, b, normal, point, depth = contacts_between(
            first[near], second[near], xyz, axes, half
        )
        rows = len(a)
        if rows:
            helper = np.where(
                np.abs(normal[:, 2:]) < 0.9, [[0, 0, 1]], [[1, 0, 0]]
            )
            tangent = np.cross(normal, helper)
            tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
            directions = np.stack(
                [normal, tangent, np.cross(normal, tangent)], 1
            ).reshape(-1, 3)
            blocks, columns = [], []
            for body, side in ((a, -1), (b, 1)):
                arm = np.repeat(point - xyz[body], 3, 0)
                blocks.append(
                    side * np.hstack([directions, np.cross(arm, directions)])
                )
                columns.append(np.repeat(body, 3)[:, None] * 6 + np.arange(6))
            J = csr_matrix(
                (
                    np.hstack(blocks).ravel(),
                    np.hstack(columns).ravel(),
                    np.arange(0, rows * 36 + 1, 12),
                ),
                shape=(rows * 3, (count + 1) * 6),
            )

            world_inverse = np.einsum(
                'nij,nj,nkj->nik', axes, inverse_inertia, axes
            )
            mass_blocks = np.zeros((count + 1, 6, 6))
            mass_blocks[:, range(3), range(3)] = inverse_mass[:, None]
            mass_blocks[:, 3:, 3:] = world_inverse
            apply = lambda impulse: np.einsum(
                'nij,nj->ni', mass_blocks, (J.T @ impulse).reshape(-1, 6)
            )

            target = np.zeros(rows * 3)
            target[::3] = np.where(depth > 0, depth / 0.04, depth / dt)
            drive = J @ np.hstack([velocity, spin]).ravel() - target
            row_size = np.asarray(abs(J).T @ np.ones(rows * 3)).reshape(-1, 6)
            scale = 1 / (
                abs(J)
                @ np.einsum(
                    'nij,nj->ni', np.abs(mass_blocks), row_size
                ).ravel()
            )
            scale = np.repeat(scale.reshape(-1, 3).min(1), 3)

            impulse = previous = np.zeros(rows * 3)
            momentum = 1.0
            for _ in range(iterations):
                next_momentum = (1 + np.sqrt(1 + 4 * momentum**2)) / 2
                look = impulse + (momentum - 1) / next_momentum * (
                    impulse - previous
                )
                step = (
                    look - scale * (J @ apply(look).ravel() + drive)
                ).reshape(-1, 3)
                step[:, 0] = step[:, 0].clip(0)
                slip = np.linalg.norm(step[:, 1:], axis=1)
                step[:, 1:] *= np.minimum(
                    1, FRICTION * step[:, 0] / np.maximum(slip, 1e-12)
                )[:, None]
                previous, impulse, momentum = (
                    impulse,
                    step.ravel(),
                    next_momentum,
                )

            change = apply(impulse)
            velocity, spin = velocity + change[:, :3], spin + change[:, 3:]
        xyz = xyz + velocity * dt
        axes = Rotation.from_rotvec(spin * dt).as_matrix() @ axes
    return np.linalg.norm(xyz[:count] - start, axis=1)


if __name__ == '__main__':
    base = [0, 0, 0.05, 0.2, 0.2, 0.1, 0, 0]
    on_top = lambda x: [x, 0, 0.15, 0.2, 0.2, 0.1, 0, 0.0]
    for x, falls in ((0, False), (0.08, False), (0.12, True)):
        moved = simulate([base, on_top(x)], (0.5, 0.5))
        print(x, moved.round(4))
        assert (moved[1] > 0.02) == falls
