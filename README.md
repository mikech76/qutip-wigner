# Wigner bench

A browser bench for the Wigner and Husimi Q functions of quantum states,
published at https://mikech76.github.io/qutip-wigner/

QuTiP is the Python library for quantum dynamics. This page is a small,
self-contained demonstration of two of its continuous-variable outputs, not a
replacement for QuTiP: `qutip.wigner(..., method="clenshaw")` and
`qutip.qfunc`. Both are computed in float64 on the CPU and in float32 on the
GPU (WebGPU), checked against QuTiP, and drawn as live 2D/3D surfaces. It also
exports the same numbers a QuTiP user would otherwise get from the library plus
`numpy.savetxt`.

The demo runs a truncated Fock state under `H = chi * n^2` and lets you switch
between the signed Wigner function and the non-negative Husimi Q. Everything
runs locally; imported data are never uploaded.

## What a QuTiP user actually gets

QuTiP is cited 5000+ times; the standard continuous-variable outputs are the
Wigner matrix, expectation values and figures. This tool produces:

| output | file | what it is |
|---|---|---|
| W matrix | `wigner_*.csv` | rows are p, columns are x, same layout as `qutip.wigner` |
| everything | `wigner_*.json` | grid, parameters, moments, integral, negativity, W |
| figure | `wigner_*.svg` | vector contour plot, opens in Inkscape/Illustrator |
| screenshot | `wigner_*.png` | the current view |
| video | `wigner_*.mp4` / `.webm` | a recording of the stage with the caption burned in, H.264 at >= 1280 px |

Scalars on the page: `<n>`, `var(n)`, `min W`, `max W`, the negativity
`(∫|W| dx dp - ∫W dx dp) / 2 = ∫_{W<0}|W| dx dp`, and `∫W dx dp` as a
normalisation check.

## States

| state | what the page builds |
|---|---|
| coherent | `qt.coherent(N, alpha)` |
| cat | `(|alpha> + |-alpha>) / sqrt(2)`, normalised by hand |
| Fock | `qt.basis(N, n)` |
| squeezed | `qt.squeeze(N, r e^{i theta}) * qt.basis(N, 0)` |

All of them then evolve under `H = chi * n^2`, which is a phase per Fock level.

Squeezing needed care. `qt.squeeze` exponentiates the *truncated* generator
`0.5 z* a^2 - 0.5 z a^dag^2`, which is unitary on the N-level space. The
textbook closed form `sqrt(1/cosh r) sum (-e^{i theta} tanh r)^m
sqrt((2m)!)/(2^m m!) |2m>` is the infinite-dimensional state cut at N, and it is
not the same thing: at N=40, r=2 it has norm 0.9545, while qutip's has norm
exactly 1, and the amplitudes differ by 0.0877. So the page exponentiates the
matrix too (on the even subspace, scaling and squaring with 18 Taylor terms),
and matches `qt.squeeze(N, z) * basis(N, 0)` to 2e-14 over N=40/80/120 and
several r and theta. A complex z is a phase, `psi(theta)_n = e^{i theta n/2}
psi(0)_n`, exact because `R a R^dag = e^{i theta} a` for `R = exp(-i theta n)`.

The cutoff is per state: 40 levels for coherent/cat/Fock, 120 for squeezed.
Here is why, at r=2, comparing W with the 240-level result on 129x129, +-8:

| N | <n> | max abs W - W(N=240) |
|---:|---:|---:|
| 40 | 10.153 | 0.0930 |
| 80 | 12.537 | 0.0358 |
| 120 | 13.025 | 0.0143 |
| 160 | 13.127 | 0.0049 |

The exact value is `sinh^2 r = 13.154`. Even 120 levels is 4.5% off the peak,
and that is visible: a squeezed state at r=2 spills outside the +-5.5 window
(`∫W = 0.71` there), and the truncation leaves W slightly negative far from the
origin. Both are properties of the truncated state, not rendering artifacts -
qutip returns the same numbers, which is what the parity table checks.

## Parity

`docs/lib/wigner.js` is a line-by-line port of `_wigner_clenshaw` and
`_wig_laguerre_val` from `qutip/wigner.py`. The coefficient tables are built
once in f64.

* CPU f64 vs `qutip.wigner`, 129x129, N=40: **5.0e-13**, which is the rounding
  of the stored reference (12 decimals), not a real difference.
* GPU f32 (WGSL, same recursion): **1.6e-7** max abs where the function is
  non-zero. f32 has 24 bits of mantissa; the Clenshaw sum is stable enough that
  the error stays at the relative 1e-6 level even though the intermediate terms
  reach 1e19.

The parity table on the page recomputes both numbers in the tab on load.

## Husimi Q

The second tab computes the Husimi Q function on the same grid and with the
same phase-space convention as `qutip.qfunc`:

```
Q(x,y) = (1 / 2*pi) * |<alpha|psi>|^2,   alpha = 0.5 * sqrt(2) * (x + i*y)
```

CPU f64 and WGSL f32; the shader builds the coherent-state coefficients by
recurrence, so no factorials or large powers are formed. Q is non-negative, so
the surface uses a separate teal-to-gold palette and the legend has no negative
side.

* GPU f32 vs `qutip.qfunc` on a cat state, alpha = 2.5, chi*t = 1.57, 256x256,
  N = 40: max abs difference **1.4e-7**, max Q difference 3.6e-8, integral
  0.97652 on both (the grid is finite and N = 40).
* The imported W matrix is Wigner-only; importing it switches back to the
  Wigner tab.
* Q is a Gaussian-smoothed W. The cat interference fringes become two broad
  lobes, a Fock state is a ring, a squeezed state is an ellipse. Wigner still
  shows the negativity and the fringes; Q shows the probability density of
  finding the state in a coherent state.

## Speed

Same machine, same state, N=40, `method="clenshaw"`, medians after warmup
(5 runs for qutip, 10 for the GPU):

| grid | qutip 5.3.1 | GPU, compute + full readback | GPU, compute straight to canvas |
|---|---:|---:|---:|
| 129x129 | 147 ms | 1.3 ms (113x) | 0.39 ms (377x) |
| 256x256 | 1835 ms | 4.0 ms (459x) | 0.70 ms (2620x) |
| 512x512 | 7472 ms | 5.0 ms (1494x) | 2.38 ms (3140x) |

The middle column is the fair comparison with `qutip.wigner`, which returns an
array: it includes copying the whole matrix back. The right column is what the
page does for the animation - the matrix never leaves the GPU.

## Layout

```
docs/
  index.html, app.js, styles.css
  lib/physics.js    states (incl. the truncated squeeze generator), Kerr, density, moments
  lib/wigner.js     f64 port of qutip's clenshaw recursion and qfunc + tables
  lib/shaders.js    WGSL: compute (clenshaw and Husimi Q), 3D surface, 2D flat, reduction
  lib/gpu.js        WebGPU device, pipelines, camera, readback
  lib/export.js     CSV / JSON / PNG / SVG contours
  lib/i18n.js, lib/urlparams.js
  ref/qutip_ref.json  sampled qutip.wigner values for the live parity table
  tools/wigner_cli.mjs        source
  tools/wigner_cli.bundle.mjs single-file build for download
test/
  ref.py            regenerates ref.json from qutip
  make_ref.py       regenerates docs/ref/qutip_ref.json (the live parity table)
  squeezed.py       regenerates squeezed_ref.json from qutip
  squeezed.mjs      squeezed state vectors vs qt.squeeze, N=40/80/120, several r/theta
  squeezed_ui.mjs   switching states rebuilds the bench at the right cutoff
  parity.mjs        CPU f64 vs ref.json
  gpu_parity.mjs    WGSL in headless Edge vs ref.json
  view.mjs          timings and screenshots
  app.mjs           loads the page, reports badge/stats/parity/errors
  q_tab.mjs         opens the Q tab, reports legend/stats/caption/errors
  q_switch.mjs      switches Wigner/Q, downloads the Q CSV and checks the header
  exports.mjs       clicks CSV/JSON/PNG/share and checks the files
  i18n.mjs          every data-i18n key exists in both languages, no duplicates
```

## Run

```bash
node test/parity.mjs          # CPU f64 vs qutip
node test/gpu_parity.mjs      # WGSL vs qutip, in headless Edge
node test/view.mjs            # ms/frame at 128..512
node test/app.mjs             # the page itself
node test/exports.mjs         # the download buttons
node test/squeezed.mjs        # qt.squeeze parity, 40 cases
cd docs && node tools/wigner_cli.mjs --kind cat --alpha 2 --grid 256 --csv w.csv
```

`test/ref.py` needs `qutip` and regenerates `test/ref.json`; the page reads the
smaller `docs/ref/qutip_ref.json` (every 4th point, 33x33 per case).

## Limits

* Pure states only, and only `H = chi * n^2`. No `mesolve`, no arbitrary
  Hamiltonians.
* The Fock cutoff is 40 levels, 120 for squeezing; the UI does not expose it.
* GPU is f32 by construction (WGSL has no f64), so the GPU path is an
  approximation of the f64 one, by about 1e-7.
* The 3D view needs WebGPU; without it the page falls back to a CPU 2D heatmap.
* The video is recorded with MediaRecorder from a 2D canvas that the page
  draws every frame: the WebGPU canvas plus the caption box, so the file says
  what the page says. It runs in real time (a slow GPU gives a choppy file, not
  a slow one). The legend and the tooltips are not in it.
* The negativity is |W| integrated over the negative region inside the finite
  window. A state that spills outside the window (a squeezed one at large r)
  loses the same mass from `∫W`, and the page shows that number next to it.
