# NumPy endpoint ordering

This header subset comes unchanged from Intel x86-simd-sort commit
`6a7a01da4b0dfde108aa626a2364c954e2c50fe1`, the submodule used by NumPy 2.4.0.
`UPSTREAM.json` records the source revision and SHA-256 of every copied file;
`LICENSE.md` is the upstream BSD-3-Clause license.

ADAMS selects the worst endpoints with NumPy's default `argsort`. Its ordering
of ties depends on the selected CPU sorting implementation and can change
which paths update net weights. The native migration therefore uses this
same implementation, through the two isolated AVX2/AVX512 translation units
in `src/dreamplace/numpy_argsort_*.cpp`. The remaining placement code keeps its
normal CPU flags. The scalar NumPy quicksort/heapsort adaptation is in
`numpy_argsort.cpp`, under the license in `../numpy/LICENSE.txt`.

There is no NumPy or Python runtime dependency. See the P4.11 migration record
for endpoint/path comparisons and the scalar, AVX2 and AVX512 probes.
