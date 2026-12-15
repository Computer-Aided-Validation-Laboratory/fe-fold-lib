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
