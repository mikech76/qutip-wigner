# Console runner

The same modules as the page, without a browser:

```bash
curl -O https://mikech76.github.io/qutip-wigner/tools/wigner_cli.bundle.mjs
node wigner_cli.bundle.mjs --kind coherent --alpha 2.5 --t 1.5708 --grid 256 --csv w.csv
node wigner_cli.bundle.mjs --kind cat --alpha 2 --grid 384 --json w.json --svg w.svg
node wigner_cli.bundle.mjs --kind coherent --t 1.5708 --device gpu --csv w.csv
node wigner_cli.bundle.mjs --kind squeezed --r 1.5 --theta 0.8 --grid 256 --csv w.csv
```

`wigner_cli.bundle.mjs` is the whole thing in one file. `wigner_cli.mjs` next to
it is the readable source; it needs the `lib/` folder, so run it from a clone.

Options: `--kind coherent|cat|fock|squeezed`, `--alpha`, `--n`, `--r`, `--theta`,
`--t` (chi·t), `--grid`, `--N` (Fock cutoff, default 40, or 120 for squeezing),
`--lim` (window half-width, default 5.5),
`--device cpu|gpu`, `--csv`, `--json`, `--svg`.

`--device gpu` runs the WGSL kernel in a headless Chromium through Playwright,
because Node has no WebGPU. The CPU path needs nothing but Node.

The CSV is the W matrix in the layout `qutip.wigner` returns (rows are y,
columns are x), so it loads straight into `numpy.loadtxt`.
