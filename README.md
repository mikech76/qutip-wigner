# Wigner bench

A browser implementation of `qutip.wigner(..., method="clenshaw")`, with a live 3D
surface and the same numbers as QuTiP.

**Try it: https://mikech76.github.io/qutip-wigner/**

![Schrödinger cat state on the 3D surface](media/wigner.png)

## What it is

The page shows the Wigner function of a truncated Fock state evolving under
`H = chi * n^2` (Kerr). Four starting states: coherent, Schrödinger cat, Fock
and squeezed vacuum. You can pause, scrub time, rotate the surface, switch to a
flat 2D view, export the result, or import a density matrix from your own script.

The evolution is real, not a parameter animation: each Fock level picks up the
phase `exp(-i * chi * t * n^2)`, which is the exact solution for this Hamiltonian.

<p>
<img src="media/dark.png" width="49%">
<img src="media/flat.png" width="49%">
</p>

## Where the math comes from

`lib/wigner.js` and the compute shader in `lib/shaders.js` are a port of
`_wigner_clenshaw` and `_wig_laguerre_val` from `qutip/wigner.py`. Same
two-stage recurrence, not a rewrite: the state-dependent coefficients are
prepared in f64, then the loop is rearranged so the GPU can run it in parallel.

QuTiP walks the diagonals of rho in Python and allocates a numpy array per
diagonal. That is where its time goes on large grids, and why the port is fast.

Squeezing is the one state where the textbook formula is not what QuTiP returns.
`qt.squeeze(N, z)` exponentiates the *truncated* generator
`0.5 z* a^2 - 0.5 z a^dag^2`, which is unitary on the N-level space; the closed
form is the infinite state cut at N, with norm 0.9545 at N=40, r=2 instead of 1.
The page exponentiates the truncated matrix too (even subspace, scaling and
squaring) and matches `qt.squeeze(N, z) * basis(N, 0)` to 2e-14. Squeezing runs
on 120 levels instead of 40: at r=2 the mean photon number is 10.15 at N=40,
12.54 at N=80 and 13.03 at N=120, against the exact 13.15.

## Accuracy

129x129, N=40, same grid and same state, against `qutip.wigner` 5.3.1:

| path | max abs difference |
|---|---:|
| CPU f64 | 5.0e-13 (the rounding of the stored reference) |
| GPU f32 | 1.6e-7 |

The page recomputes this table in your browser on load, for seven states, so you
do not have to trust the numbers above. The squeezed row is at N=120, which is
its own cutoff; it reads 3.5e-15 in float64 and 2.3e-7 in float32.

## Speed

Same machine, same state, N=40, `method="clenshaw"`, medians after warmup
(5 runs for qutip, 10 for the GPU):

| grid | qutip 5.3.1 | GPU, compute + full readback | GPU, compute straight to canvas |
|---|---:|---:|---:|
| 129x129 | 147 ms | 1.3 ms (113x) | 0.39 ms (377x) |
| 256x256 | 1835 ms | 4.0 ms (459x) | 0.70 ms (2620x) |
| 512x512 | 7472 ms | 5.0 ms (1494x) | 2.38 ms (3140x) |

The middle column is the fair comparison with `qutip.wigner`, which returns an
array: it includes copying the whole matrix back to JavaScript. The right
column is what the page does for the animation - the matrix never leaves the
GPU, the surface is drawn straight from the compute buffer.

## Results you can take away

What `qutip.wigner` plus `numpy.savetxt` would give you:

- **CSV** - the W matrix in the same layout (rows are p, columns are x)
- **JSON** - grid, parameters, moments, integral, negativity, W
- **SVG** - vector contour lines, opens in Inkscape or Illustrator
- **PNG** - the current view with a caption burned in; the caption can be turned off
- **MP4 / WebM** - the camera button on the stage records it, caption included:
  pause, scrub, draw the level line, switch the checkerboard and the light while
  it runs, stop when you are done, then download or delete. Chromium records
  H.264 at 1280 px wide or more.
- **GIF** - the same recording at 480 px and 10 fps, ready to download when you
  stop; it is a loss-leader format, so treat the MP4 as the good copy

On screen, live: `<n>`, `var(n)`, `min/max W`, the negativity
`(integral(|W|) - integral(W)) / 2 dx dp`, the integral itself as a
normalisation check, and the Fock distribution.

## Bring your own data

Since 1.6 you can drop in your own result instead of the three built-in states:
a density matrix (`rho_re` / `rho_im`), Fock amplitudes, a precomputed Wigner
matrix in the same JSON the page exports, or the CSV the page itself produces.
The grid is optional, hermiticity is checked (and reported, not silently fixed),
and the numbers on the right are recomputed from what you loaded.

That is the part that turns the demo into something you can use on a result from
your own script: compute rho in Python, export it, look at it from any angle,
find the extrema, take a figure.

## Also in the page

- 3D surface with orbit, zoom, transparency, and a light that can orbit on its own
- a checkerboard fixed in phase space, with a size slider; the figures shear under
  `H = chi n^2` rather than rotate rigidly, so a turning grid would be misleading
- a level line that follows the cursor, like a contour on a map
- local extrema with values, picked by topographic prominence, so a bump on the
  shoulder of a taller one is not marked
- light and dark theme; the light one is the default
- the grid is chosen automatically on first load by measuring the GPU time, so a
  phone starts at 192 or 128 instead of a slideshow at 384

## Command line

The same modules run in Node, without a browser:

```bash
curl -O https://mikech76.github.io/qutip-wigner/tools/wigner_cli.bundle.mjs
node wigner_cli.bundle.mjs --kind cat --alpha 2 --grid 256 --csv w.csv --svg w.svg
node wigner_cli.bundle.mjs --kind coherent --t 1.5708 --device gpu --json w.json
node wigner_cli.bundle.mjs --kind squeezed --r 1.5 --theta 0.8 --grid 256 --csv w.csv
```

`--device gpu` needs Playwright and a Chromium-based browser, because Node has
no WebGPU. The CPU path needs nothing but Node.

## Files

```
index.html, app.js, styles.css
lib/physics.js     states (incl. the truncated squeeze generator), Kerr, density
lib/wigner.js      f64 port of the Clenshaw recursion + coefficient tables
lib/shaders.js     WGSL: compute, 3D surface, 2D flat, reduction
lib/gpu.js         device, pipelines, camera, readback
lib/export.js      CSV / JSON / PNG / SVG, CLI bundle
lib/i18n.js        ru / en
ref/qutip_ref.json sampled qutip.wigner values for the live parity table
tools/             console runner
```

## Limits

- the built-in state generation and time evolution cover pure states under
  `H = chi * n^2` only, with a Fock cutoff of 40 levels (120 for squeezing)
- imported density matrices, amplitudes and precomputed Wigner grids can be
  viewed and exported, but they are not time-evolved
- the GPU path is float32, so it is an approximation of the float64 one by about 1e-7
- not a replacement for `mesolve` or for arbitrary Hamiltonians

## Roadmap

1. Husimi Q, switchable with Wigner on the same state
2. density matrix heatmap next to the Fock distribution
3. decoherence / Lindblad, as a separate tab

The order is not fixed. If a particular QuTiP calculation is slow in your work,
say so - that is the best argument for what to build next.

## Licence and credits

MIT for this project, see `LICENSE.txt`. The Wigner algorithm is QuTiP's, under
BSD-3-Clause, see `NOTICE.txt`.

Author: Mikech76 - https://github.com/mikech76/qutip-wigner

Built with an AI assistant; every number was checked against QuTiP.
