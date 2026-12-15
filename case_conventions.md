# Case conventions

World nodes are stored in metres, in native Riley connectivity order.
The camera table stores a row-major world-to-camera rotation and a
translation in metres. Apply them as `p_cam = R p_world + t` with column
vectors. The camera origin in world coordinates is `-R^T t`. The
right-handed camera frame looks along negative Z, with X right and Y up.
The frozen catalogue uses identity camera poses and stores the realized
element poses in the world nodes.

Write `(X,Y,Z) = (x_cam,-y_cam,-z_cam)`. Depth is `Z`, and the
normalized sensor query is `(qx,qy) = (X/Z,Y/Z)`. The sensor origin is
at the upper left and Y increases down. Projection in pixels adds the
principal point and scales by focal length divided by the pitch on each
axis. A regular supersampling grid with rate `s` has centers at
`(i+0.5)/s` along each axis. Arbitrary rays have no implied pixel or
subpixel index. Off-sensor queries are admissible.

## Native parent slots

| Elements | Parent slots in zero-based order |
| --- | --- |
| Tri3 | (0,0), (1,0), (0,1) |
| Tri6 | Tri3 slots, then (½,0), (½,½), (0,½) |
| Quad4 | (−1,−1), (1,−1), (1,1), (−1,1) |
| Quad8 | Quad4 slots, then (0,−1), (1,0), (0,1), (−1,0) |
| Quad9 | Quad8 slots, then (0,0) |

For canonical `(u,v)`, the native triangle coordinates are `(v,u)`
and native quad coordinates are `(2v-1,2u-1)`. The canonical-to-native
node permutations are `[0,2,1]` for Tri3, `[0,2,1,5,4,3]` for Tri6,
and `[0,3,2,1,7,6,5,4,8]` truncated to the node count for quads.

The shape functions are the unique nodal interpolants on those slots.
In fixed ascending order the monomials are 1, ξ, η, ξ², ξη, η², ξ²η,
ξη², ξ²η². Tri3 uses the first three, Tri6 the first six, Quad4 uses
1, ξ, η, ξη, Quad8 uses the first eight and Quad9 uses all nine. Missing
coefficients are zero. Interpolation coefficients are dimensionless and
the three camera-coordinate polynomials have coefficients in metres.
The exact model interprets each represented f64 input as its binary
rational value before applying the camera transform and interpolation.

## Roots and facing

Solve `F=X-qx*Z` and `G=Y-qy*Z` in native coordinates. Each equation
can be scaled by a positive common denominator and divided by its
positive integer content. A root is admissible if it is in the closed
parent domain and has strictly positive depth. Triangles require
ξ ≥ 0, η ≥ 0 and ξ + η ≤ 1. Quads require both coordinates in [−1,1].
The nearest root has the least positive depth. Facing is evaluated
independently of admissibility and depth selection.

Set `P=(X,Y,Z)` and `N=∂P/∂ξ × ∂P/∂η`. A negative `P·N` is front
facing, positive is back facing, and zero is tangent. At a root,
the determinant of the Jacobian of `(F,G)` has the sign of `P·N`
because depth is positive. The legacy canonical parameter transpose
flips this sign. A numerical facing estimate close to zero is uncertain.

## Numerical and algebraic tolerances

The legacy Newton oracle uses a 1e-9 px reprojection tolerance,
a 1e-10 canonical parent tolerance and a 1e-8 canonical parent
merge radius. Its stability and analytic checks qualify numerical
results. For cross-solver comparisons, match root coordinates using
a native parent distance of 1e-7 and a depth difference of 1e-9 m.

CGAL admits roots using exact predicates and returns rational bounds.
The adapter refines absolute coordinate bounds and evaluates depth
with rational interval arithmetic. It reports unresolved ordering
if the depth intervals still overlap at the refinement limit. A
resolved export also requires a forward residual within 1e-9 px
and a depth approximation within 1e-9 m of both certified bounds.
The decimal coordinates in the roots table are approximations.
