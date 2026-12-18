# Next-day wildfire spread · Interactive validation study

[Open the live study](https://ndws-wildfire.pages.dev/) ·
[Read the paper](../report/report.pdf) ·
[View slides](../presentation/presentation.pdf) ·
[Team contributions](../contribution_report.pdf)

Explore where the models agree, how their scores compare with observed fire rates
and what happens when the number of alerts is limited. The maps show historical
NDWS validation examples at 1 km resolution. They do not describe current fire conditions.

## Run locally

Use the repository root for the commands below. Python 3.11 with NumPy and SciPy
is enough for the build. Install these dependencies once in a virtual environment.

```sh
python -m pip install numpy==2.4.6 scipy==1.17.1
python -m website.build
```

Open `website/dist/index.html` directly in a browser. The complete site works offline.
A local HTTP server is optional. Run `python -m http.server 8000 --bind 127.0.0.1 --directory website/dist`
and visit <http://127.0.0.1:8000/>. Keep the server root limited to `dist`.

Drag a chart to rotate, use Shift + drag to pan, or choose **2D** for a flat view.
Press **P** for presentation mode, use the arrow keys to move and **Esc** to exit.
The opening video has a pause button and respects reduced motion.

## What each view measures

| View | Interpretation |
| --- | --- |
| [Explorer](https://ndws-wildfire.pages.dev/#explorer) | Inspect 12 selected 64 × 64 tiles. Compare terrain, previous fire, model outputs and next-day labels. The gallery illustrates individual cases. |
| [Models](https://ndws-wildfire.pages.dev/#models) | Compare model families on 625 tiles. The FireComp and speed tabs use the original full-validation measurements on 1,877 tiles. |
| [Reliability](https://ndws-wildfire.pages.dev/#reliability) | Compare predicted probabilities with observed rates, move the decision threshold and inspect overlapping views. |
| [Alert budget](https://ndws-wildfire.pages.dev/#budget) | Hold the total alert capacity at 1% or 2% of observed pixels and vary the share reserved for distant outer areas. Ties receive fractional weight. |
| [Agreement](https://ndws-wildfire.pages.dev/#agreement) | Count which of 36,542 observed fire pixels either model detects. The 40 × 40 grid is for display. Cutoff changes use the original paired FP32 scores. |

The two ensembles use 789 fitting tiles and 625 assessment tiles after the
overlap check. The assessment includes 2,504,914 pixels with known labels.
The agreement chart conditions on fire, so it cannot estimate false positives.
FireComp compares six paired seeds after 6,552 updates per run. See the
[analysis protocol](../analysis/README.md) for the splits and metrics.

## Reproduce and verify

```sh
python -m website.build --check
python -m unittest discover -s website/tests -v
```

The first command rebuilds in memory and fails on missing, extra or stale files
without changing the output. The tests check thresholds, tied scores, source PDFs,
asset paths, published chart hashes and repeatable ZIP creation. If the research
changes, review the new chart values against the paper before updating the hashes.

Browser tests are optional. They use Node.js 22 or 24, pnpm and installed Chrome.
Only the test runner needs Node.js. Build the site first.

```sh
pnpm --dir website install --frozen-lockfile --ignore-scripts
pnpm --dir website test
```

The suite runs offline in headless Chrome. It exercises the five charts, map controls,
thresholds, budgets, fullscreen, image export, presentation mode and mobile layout.
Set `CPU=1` to repeat with WebGL disabled, `BROWSER=msedge` to use installed Edge,
or `SNAPSHOTS=./snapshots` to keep screenshots in the test working directory.

## Source and release

- [source/](source/) contains the HTML template, styles, plotting code and controls.
  Edit the template here. Its relative paths are resolved after the build.
- [assets/](assets/) holds local media, fonts, graphics and license files.
- [export.py](export.py) rebuilds the chart data using the [frozen bundle](../analysis/validation.npz)
  and [published summaries](../results/reliability/). It checks input hashes, tile membership,
  decision counts, Brier scores and alert budgets. No training, test labels or GPU are required.
- [data/](data/) adds the selected input layers, seed-42 U-Net gallery scores, two elevation
  maps and a small extract of the archived transfer and efficiency tables. The main build
  works from a source checkout without Git history or private experiment folders.
- [build.py](build.py) assembles only the public files and copies the three PDFs from the
  repository paths linked above. Rebuild whenever a document changes.

To audit the two small inputs against the original experiment files, run
`python -m website.prepare` in the research checkout. This optional step needs
`data/processed/val_x.npy`, the seed-42 prediction in `handoff/validation_v2/runs/`
and Git revision `c6fa044`. Use `--repo PATH` for a separate checkout or `--out PATH`
to reconstruct the inputs in a new directory for comparison.

Run `python -m website.build --zip` to produce a verified local
`website/Wildfire-Cloudflare.zip` for Cloudflare Pages. The ZIP has `index.html` and
`_headers` at the root. Only upload the generated archive or the contents of `dist/`.
The build never publishes anything. Generated files and local dependencies are ignored by Git.

## Credits

The opening footage is an illustrative silent loop adapted from
[Wildfire on the Mountain](https://www.pexels.com/video/wildfire-on-the-mountain-7543653/)
by Arnav Kainthola. The academy logo comes from the team presentation.
The bundled [Three.js r160](assets/three-LICENSE.txt) uses the MIT license.
Font licenses are included for [Anton](assets/anton-OFL.txt), [IBM Plex Mono](assets/ibmplexmono-OFL.txt),
[Inter](assets/inter-OFL.txt) and [Space Grotesk](assets/spacegrotesk-OFL.txt).
See the [project citation](../README.md#license--citation) and paper for the dataset sources.
