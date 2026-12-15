# Licensing

The project uses GPL-3.0-or-later. The initial source licence is retained
in [LICENSE-MIT](../LICENSE-MIT). The maintainer confirmed ownership and
approved removal of the Riley file-header blocks from the migrated
isolated-element routines. The frozen data retains its source provenance.

The Ubuntu 24.04 local native checks used CGAL 5.6 (5.6-1build3) and
msolve 0.6.5 (0.6.5-1build2). CGAL's Algebraic Kernel headers carry
LGPL-3.0-or-later terms or a commercial licence. The Ubuntu msolve
package identifies the solver source as GPL-2.0-or-later in its
distribution copyright file. msolve is invoked as an optional separate
executable. The CGAL build uses GMP, MPFR, MPFI and Boost headers.

Build the executable locally from source. Before distributing a linked
binary, audit the packaged transitive dependencies, include applicable
notices and satisfy their respective source obligations. Define and
approve the dataset's licence separately before any public upload.
