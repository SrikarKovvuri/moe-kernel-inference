# PhaseMoE experiment dashboard

Public site: https://srikarkovvuri.github.io/moe-kernel-inference/

The plain HTML dashboard includes selected comparisons and a complete tracked-file
evidence inventory generated from the repository at deployment time. It does not
launch benchmarks, change source results, or infer missing measurements.

## Build and view

From the repository root, using Python 3.12 and its standard library:

```sh
python3 scripts/build_experiment_dashboard.py --output /tmp/phasemoe-dashboard
python3 -m http.server 8000 --directory /tmp/phasemoe-dashboard
```

Open http://localhost:8000/. Serving this source folder alone supports the selected
comparisons; the full inventory requires the build command.

## Coverage

Every tracked file outside generated dashboard files, nonfunctional design_mockups,
and workflow definitions is indexed. UTF-8 CSV, TSV, JSON, JSONL and NDJSON files
are copied verbatim and loaded on demand, including structured ZIP members.
Git blob hashes identify original bytes. Other artifacts link to their source at
the recorded commit. ZIP members identify both the parent archive and member path.

Counts include configurations, manifests, environment records, and diagnostics;
they are not counts of independent runs. Untracked or private data are not included.
The inventory records its commit, exclusions, per-study counts, sizes and schemas.
The existing 10-file archive supplies the selected comparison summaries.

## Deployment

GitHub Actions rebuilds the inventory from the checked-out commit on pushes to main.
Only the generated static site is uploaded; no Python service or credentials are
needed by visitors. Data are deduplicated by content hash to limit artifact size.

Dashboard code was generated with AI assistance and checked against the original
result records. The separate design_mockups folder is nonfunctional and excluded.
