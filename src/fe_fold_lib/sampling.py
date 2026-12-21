"""Overlap enrichment for isolated-element projection probes."""
import numpy as np
from shapely.geometry import Polygon

from .basis import NODES, derivatives, evaluate, polynomial
from .geometry import FOCAL_PX, facing
from .newton import scipy_audit, start_grid


def corners(element):
    return NODES[element][:3 if element == "tri6" else 4]


def clip(vertices, axis, level, sign):
    out = []
    for a, b in zip(vertices, np.roll(vertices, -1, axis=0)):
        aa, bb = sign * (a @ axis - level), sign * (b @ axis - level)
        if aa >= 0:
            out.append(a)
        if aa * bb < 0:
            out.append(a + aa / (aa - bb) * (b - a))
    return np.asarray(out)


def outline(vertices, n):
    tt = np.arange(n)[:, None] / n
    return np.concatenate([a + tt * (b - a) for a, b in zip(vertices, np.roll(vertices, -1, axis=0))])


def projected_polygons(mapping, regions, samples):
    polys = []
    for region in regions:
        points = mapping(outline(region, samples))
        poly = Polygon(points[:, :2] / points[:, 2:])
        if not poly.is_valid or poly.area <= 0:
            return None
        polys.append(poly)
    return polys


def projected_contours(element, poly, resolution):
    import contourpy
    from shapely.geometry import LineString

    line = np.linspace(0, 1, resolution)
    u, v = np.meshgrid(line, line)
    face = facing(poly, np.stack((u, v), axis=-1))
    parent = Polygon(corners(element))
    curves = []
    for contour in contourpy.contour_generator(x=line, y=line, z=face).lines(0):
        inside = LineString(contour).intersection(parent)
        for segment in getattr(inside, "geoms", (inside,)):
            if segment.geom_type == "LineString" and not segment.is_empty:
                curves.append(np.asarray(segment.coords))
    return curves


def enriched_rays(element, nodes, info, rays, strategies, seed, boundary_samples=128):
    from shapely import contains_xy, from_wkb
    from shapely.ops import unary_union

    if "fold_axis" in info:
        axis = np.asarray(info["fold_axis"])
        critical = info["critical_level"]
        regions = [clip(corners(element), axis, critical, sign) for sign in (-1, 1)]
        poly = polynomial(element, nodes)
        branches = projected_polygons(
            lambda uv: evaluate(poly, uv), regions, boundary_samples
        )
        if branches is None:
            return rays, strategies
        intersection = branches[0].intersection(branches[1])
    elif info.get("overlap_probe_regions"):
        intersection = unary_union([from_wkb(bytes.fromhex(region)) for region in info["overlap_probe_regions"]])
    else:
        return rays, strategies
    rng = np.random.default_rng(seed)
    bounds = intersection.bounds
    if not bounds or intersection.area <= 0:
        return rays, strategies
    fill = intersection.area / ((bounds[2] - bounds[0]) * (bounds[3] - bounds[1]))
    points = rng.uniform(bounds[:2], bounds[2:], size=(min(65536, max(512, int(512/fill))), 2))
    points = points[contains_xy(intersection, points[:, 0], points[:, 1])][:128]
    mask = [i for i, tag in enumerate(strategies) if tag == "projected_box"][:len(points)]
    rays = np.array(rays, copy=True)
    strategies = list(strategies)
    for index, point in zip(mask, points):
        rays[index] = point
        strategies[index] = "overlap_targeted"
    return rays, strategies


def rare_measurements(element, nodes, info):
    """Measure area by root counts between projected boundary and critical curves."""
    from shapely.geometry import LineString
    from shapely.ops import nearest_points, polygonize
    from shapely import unary_union

    poly = polynomial(element, nodes)
    focal_px = info.get("focal_px",FOCAL_PX)
    previous = None
    result = None
    curvature = None
    overlap_regions = []
    for n in (129, 257, 513):
        curves = projected_contours(element, poly, n)

        def project(uv):
            values = evaluate(poly, uv)
            return values[:, :2] / values[:, 2:]

        boundary = LineString(project(outline(corners(element), n))).union(
            LineString(project(np.array([outline(corners(element), n)[-1], corners(element)[0]]))))
        lines = [boundary]
        for curve in curves:
            points = project(curve)
            if np.linalg.norm(curve[0] - curve[-1]) > 1e-8:
                from shapely.geometry import Point
                for j in (0, -1):
                    points[j] = nearest_points(Point(points[j]), boundary)[1].coords[0]
            lines.append(LineString(points))
        areas = np.zeros(2)
        current_regions = []
        for region in polygonize(unary_union(lines, grid_size=1e-11)):
            if region.area <= 1e-15:
                continue
            ray = np.array(region.representative_point().coords[0])
            count = len(scipy_audit(element, poly, ray, start_grid(element, 9),focal_px))
            if count:
                areas[1] += region.area
                if count > 1:
                    areas[0] += region.area
                    current_regions.append(region.wkb_hex)
        if not areas[1]:
            continue
        if current_regions:
            overlap_regions = current_regions
        fraction = areas[0] / areas[1]
        error = abs(previous - fraction) if previous is not None else None
        result = dict(achieved=fraction, numerator_px2=areas[0]*focal_px**2,
                      denominator_px2=areas[1]*focal_px**2, contour_resolution=n,
                      uncertainty=error, converged=error is not None and error <= min(.0001,max(1e-8,.02*fraction)) and areas[0] > 0,
                      method="Polygonized projected critical and boundary curves with independent region root counts")
        previous = fraction
        if result["converged"]:
            break
    if curves:
        uv = np.concatenate(curves)
        xyz = evaluate(poly, uv)
        jac = derivatives(poly, uv)
        q = xyz[:, :2] / xyz[:, 2:]
        projected = jac[:, :2] - q[..., None] * jac[:, 2, None, :]
        direction = np.linalg.svd(projected)[2][:, -1]
        tangent = np.einsum("nij,nj->ni", jac, direction)
        forward = derivatives(poly, uv + 1e-4 * direction)
        backward = derivatives(poly, uv - 1e-4 * direction)
        second = np.einsum("nij,nj->ni", (forward-backward) / 2e-4, direction)
        normals = np.cross(jac[:, :, 0], jac[:, :, 1])
        curvature = np.max(np.abs(np.sum(second * normals, axis=1)) /
                           (np.linalg.norm(normals, axis=1) * np.sum(tangent*tangent, axis=1)))
    if result is not None and not result["converged"]:
        result.update(achieved=None, numerator_px2=None, denominator_px2=None,
                      reason="Projected area estimate did not converge to a positive overlap")
    return result, dict(curvature_per_m=curvature, contour_resolution=n,
                        method="Maximum normal curvature along the projected near-null direction"), overlap_regions
