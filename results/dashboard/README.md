# PhaseMoE experiment dashboard

Static export of selected archived experiment results. No benchmarks are run.

From the repository root:

```sh
python3 -m http.server 8000
```

Open http://localhost:8000/results/dashboard/ in a browser. Serve this directory
on any static host for anonymous web access. The separately hosted preview at
https://phasemoe-experiments-dec18.aedinpereira.chatgpt.site is owner-private.

Source data and blob SHAs are embedded in data/archive.json. The dashboard
contains hardware/workload filters, baseline comparisons, CSV export, telemetry,
and explicit quality caveats. It shows a selected subset of the repository's
recorded experiments. It does not establish that experiments were rerun.

Training curves and hyperparameter sweep records are unavailable in this export.
The separate design_mockups directory contains nonfunctional interface sketches
and is not experimental evidence or a performance contribution.

Dashboard code was generated with AI assistance; no profiling interpretation or
new performance reasoning is supplied. Comparisons are arithmetic views of
archived measurements. See each source study for its original analysis.

## GitHub Pages

The deployment workflow publishes this directory at
https://srikarkovvuri.github.io/moe-kernel-inference/ after changes reach main.
GitHub Pages is enabled with Source set to GitHub Actions. Deployment
50356001204 succeeded on December 18, 2026. The public page and its archive
were verified to return HTTP 200 without authentication.

The final H100 table includes the archived stock-first and fused-first paired
summaries and GSM8K task scores, separately from the earlier cross-hardware study.
