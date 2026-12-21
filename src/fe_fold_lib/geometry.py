"""Independent fold geometry calculations for sampling."""
import hashlib

import numpy as np
from scipy.optimize import brentq

from . import settings as p
from .basis import domain, derivatives, evaluate, polynomial, tensor


FOCAL_PX = p.FOCAL/p.PITCH


def stream_seed(*parts):
    return p.SEED+int.from_bytes(hashlib.sha256(repr(parts).encode()).digest()[:8],"little")


def facing(poly,uv):
    xyz=evaluate(poly,uv)
    jac=derivatives(poly,uv)
    # Reversing native parent axes and converting camera axes makes + projected
    # canonical Jacobian correspond to a front-facing native normal.
    normal=np.cross(jac[...,0],jac[...,1])
    return np.sum(normal*xyz,axis=-1)/(np.linalg.norm(normal,axis=-1)*np.linalg.norm(xyz,axis=-1))


def fold_points(element,poly,count):
    nodes=tensor(element,17)
    faces=facing(poly,nodes)
    pairs=[]
    # Find sign changes between neighbours on the parent lattice.
    lookup={tuple(uv):i for i,uv in enumerate(nodes)}
    for i,uv in enumerate(nodes):
        for step in ((1/16,0),(0,1/16)):
            j=lookup.get(tuple(uv+step))
            if j is not None and faces[i]*faces[j]<0:
                pairs.append((uv,nodes[j]))
    if not pairs:
        return np.empty((0,2))
    out=[]
    for i in np.linspace(0,len(pairs)-1,min(len(pairs),max(3,count)),dtype=int):
        a,b=pairs[i]
        try:
            t=brentq(lambda t:facing(poly,a+(b-a)*t),0,1)
        except ValueError:
            # At a near-zero lattice value, batched and scalar evaluation
            # can round to opposite signs. This pair has no resolved bracket.
            continue
        root=a+(b-a)*t
        direction=(b-a)/np.linalg.norm(b-a)
        for offset in (-.005,.005,-.0001,.0001):
            uv=root+offset*direction
            if domain(element,uv,1e-7):
                out.append(uv)
    return np.asarray(out).reshape(-1,2)


def targets(element, nodes, info, count, seed):
    poly=polynomial(element,nodes)
    rng=np.random.default_rng(seed)
    sample=rng.random((2*count,2))
    if element.startswith("tri"):
        reflected=sample.sum(axis=1)>1
        sample[reflected]=1-sample[reflected]
    uv=sample[:count//2]
    edge_sample=sample[count//2:]
    # Move a distinct set of points to an interior strip near each parent edge.
    r=np.arange(len(edge_sample))%(3 if element.startswith("tri") else 4)
    for i,values in enumerate(edge_sample):
        distance=10**rng.uniform(-5,-2)
        if r[i]<2:
            values[r[i]]=distance
        elif element.startswith("tri"):
            values[:]*=(1-distance)/values.sum()
        else:
            values[r[i]-2]=1-distance
    fine=tensor(element,33)
    xyz=evaluate(poly,fine)
    box=xyz[:,:2]/xyz[:,2,None]
    lo,hi=box.min(axis=0),box.max(axis=0)
    margin=.04*(hi-lo)
    out=[]
    if info["family"]=="D":
        out.append((np.zeros(2),"analytic_cusp"))
    folds=fold_points(element,poly,max(1,count//16))
    budget=min(count//4,len(folds))
    for kind,pts in (("near_fold",folds[:budget]),("near_edge",edge_sample[:count//8]),("forward",uv)):
        xyz=evaluate(poly,pts)
        out.extend((q,kind) for q in xyz[:,:2]/xyz[:,2,None])
    out.extend((q,"projected_box") for q in rng.uniform(lo-margin,hi+margin,(count-len(out),2)))
    return out


def fold_points_v2(element, poly, count, zero_tol=1e-9):
    """129x129 facing lattice with 3-direction triangle edges and zero capture."""
    n_grid = 129
    step = 1.0 / (n_grid - 1)
    nodes = tensor(element, n_grid)
    faces = facing(poly, nodes)
    lookup = {
        (round(float(uv[0]) * (n_grid - 1)), round(float(uv[1]) * (n_grid - 1))): i
        for i, uv in enumerate(nodes)
    }
    if element.startswith("tri"):
        steps = ((1, 0), (0, 1), (-1, 1))
    else:
        steps = ((1, 0), (0, 1))

    pairs = []
    zeros = []
    for i, uv in enumerate(nodes):
        if abs(float(faces[i])) <= zero_tol:
            zeros.append(uv)
        key_u = round(float(uv[0]) * (n_grid - 1))
        key_v = round(float(uv[1]) * (n_grid - 1))
        for du, dv in steps:
            j = lookup.get((key_u + du, key_v + dv))
            if j is not None and float(faces[i]) * float(faces[j]) < 0.0:
                pairs.append((uv, nodes[j]))

    out = []
    for uv in zeros[: max(1, count // 8)]:
        out.append(uv)
    if pairs:
        indices = np.linspace(
            0, len(pairs) - 1, min(len(pairs), max(3, count)), dtype=int
        )
        for idx in indices:
            a, b = pairs[idx]
            try:
                t_val = brentq(
                    lambda t: float(facing(poly, a + (b - a) * t)), 0.0, 1.0
                )
            except ValueError:
                continue
            root = a + (b - a) * t_val
            direction = (b - a) / np.linalg.norm(b - a)
            for offset in (-0.005, 0.005, -0.0001, 0.0001):
                uv = root + offset * direction
                if domain(element, uv, 1e-7):
                    out.append(uv)
    return np.asarray(out).reshape(-1, 2) if out else np.empty((0, 2)), nodes


def targets_v2(element, nodes, info, count, seed):
    """v2 sampling profile: 129x129 lattice, near-cusp probes, exact budget."""
    poly = polynomial(element, nodes)
    rng = np.random.default_rng(seed)
    folds, lattice_nodes = fold_points_v2(element, poly, max(1, count // 16))

    # Reuse 129x129 lattice evaluations for projected bounding box (+4% margin)
    xyz_lat = evaluate(poly, lattice_nodes)
    box = xyz_lat[:, :2] / xyz_lat[:, 2:3]
    lo, hi = box.min(axis=0), box.max(axis=0)
    margin = 0.04 * (hi - lo)

    out = []
    # Analytic cusp / high-multiplicity witness + logarithmic probes
    if (
        info.get("family") == "D"
        or "three_root_ray" in info
        or "four_root_ray" in info
    ):
        if "four_root_ray" in info:
            cusp_q = np.asarray(info["four_root_ray"], dtype=float)
        elif "three_root_ray" in info:
            cusp_q = np.asarray(info["three_root_ray"], dtype=float)
        else:
            cusp_uv = np.asarray(
                info.get("cusp_uv", [0.33, 0.33]), dtype=float
            )
            cusp_xyz = evaluate(poly, cusp_uv.reshape(1, 2))[0]
            cusp_q = cusp_xyz[:2] / cusp_xyz[2]
        out.append((cusp_q, "analytic_cusp"))
        span = float(max(hi[0] - lo[0], hi[1] - lo[1], 1e-6))
        for scale in (1e-4, 5e-4, 2e-3, 1e-2):
            for angle in np.linspace(0.0, 2.0 * np.pi, 7, endpoint=False):
                if len(out) >= 32:
                    break
                dq = scale * span * np.array([np.cos(angle), np.sin(angle)])
                out.append((cusp_q + dq, "near_cusp"))

    sample = rng.random((2 * count, 2))
    if element.startswith("tri"):
        reflected = sample.sum(axis=1) > 1.0
        sample[reflected] = 1.0 - sample[reflected]
    uv_fwd = sample[: count // 2]
    edge_sample = sample[count // 2 :]
    n_edges = 3 if element.startswith("tri") else 4
    edge_idx = np.arange(len(edge_sample)) % n_edges
    for i, vals in enumerate(edge_sample):
        dist = 10.0 ** rng.uniform(-5.0, -2.0)
        if edge_idx[i] < 2:
            vals[edge_idx[i]] = dist
        elif element.startswith("tri"):
            vals[:] *= (1.0 - dist) / vals.sum()
        else:
            vals[edge_idx[i] - 2] = 1.0 - dist

    budget_fold = min(count // 4, len(folds))
    budget_edge = min(count // 8, len(edge_sample))
    budget_fwd = max(0, min(len(uv_fwd), count // 2 - len(out)))
    for kind, pts in (
        ("near_fold", folds[:budget_fold]),
        ("near_edge", edge_sample[:budget_edge]),
        ("forward", uv_fwd[:budget_fwd]),
    ):
        if len(pts) == 0:
            continue
        xyz = evaluate(poly, pts)
        out.extend((q, kind) for q in xyz[:, :2] / xyz[:, 2:3])

    remaining = max(0, count - len(out))
    if remaining > 0:
        box_pts = rng.uniform(lo - margin, hi + margin, (remaining, 2))
        out.extend((q, "projected_box") for q in box_pts)
    return out[:count]
