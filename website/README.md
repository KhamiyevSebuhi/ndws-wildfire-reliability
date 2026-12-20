# Next-day wildfire spread · Official test explorer

[Open the live study](https://ndws-wildfire.pages.dev/) ·
[Read the paper](../report/report.pdf) ·
[View slides](../presentation/presentation.pdf) ·
[Team contributions](../contribution_report.pdf)

Explore where the models agree, how their scores compare with observed fire rates
and what happens when the number of alerts is limited. The maps show historical
NDWS test examples at 1 km resolution. They do not describe current fire conditions.

The hosted Research paper links open the current [PDF on GitHub](https://github.com/KhamiyevSebuhi/ndws-wildfire-reliability/blob/main/report/report.pdf).
Opening the downloaded index.html from disk uses the bundled PDF instead.

## Run locally

Use the repository root for the commands below. Use the same Python environment as the project analysis.
The public build reads the committed analysis tables and chart subset.

```sh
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
| [Models](https://ndws-wildfire.pages.dev/#models) | Compare persistence, 16 supplementary runs (two six-seed means and four individuals) and two ensembles. Performance uses validation-fitted thresholds for score maps. FireComp compares matched seeds at 0.5. AP always uses the full ranking. Speed is a separate hardware benchmark of seven ensembles. |
| [Reliability](https://ndws-wildfire.pages.dev/#reliability) | Compare 15 calibration bins, explore 1,001 cutoffs, inspect spatial strata and align tiles #327 and #315. The fitted option uses the exact validation threshold. Recall in the overlap view pools 2,691 positive positions from 292 pairs, including 98 pairs with positives. |
| [Alert budget](https://ndws-wildfire.pages.dev/#budget) | Split a fixed number of alerts between the full population and distant outer locations. Fractional counts reflect tied scores. The 0% and 10% reserves reproduce the paper. Other reserves are exploratory. |
| [Agreement](https://ndws-wildfire.pages.dev/#agreement) | Inspect 84,331 observed fire pixels. Counts use FP32 score pairs, independent of the 40 × 40 histogram used for display. This view excludes negatives. |

The study uses 6,727,699 observed pixels on 1,689 official test tiles.
Thresholds and calibration were fixed using 789 validation tiles.
Individual results were checked after the ensemble evaluation.
The overlap analysis counts positions, not unique fire incidents.
See the [analysis protocol](../analysis/README.md) and [paper](../report/report.pdf).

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
- [export.py](export.py) checks the [official analysis](../analysis/official_test.py),
  decision counts, budget totals, gallery and fire-pixel agreement. The standard build
  needs neither GPU access nor the complete test arrays.
- [data/](data/) holds the 12 examples, overlap mask, fire-pixel score pairs, threshold
  counts, allocation summaries and archived hardware measurements.
- [build.py](build.py) assembles only the public files and copies the three PDFs from
  the repository paths linked above. Rebuild whenever a document changes.

For an independent check, run `python -m website.prepare` in the research checkout.
This reads the private test handoff and Git revision `c6fa044` for timings.
Use `--repo PATH` for a separate checkout or `--out PATH` to recreate the two chart
inputs in a new directory. Keep the private arrays out of the release.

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
