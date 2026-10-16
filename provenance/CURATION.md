# Curation and provenance

Prepared 16 October 2026 from the local development workspace. Only files
inside the curated bundle were edited. No posterior was sampled or refit
during preparation.

`source_files.json` records the original relative path and SHA-256 for
every copied file. `bundle_manifest.json` at the repository root records
the distributed bytes. Differences between those hashes identify curated
files. Generated documentation and verification scripts have no source
entry. The numerical packages in all three runtime `vendor/` trees and the
finalized observation CSVs and mesh inputs remain byte-for-byte unchanged.

Changes to runnable code:

- Higher-resolution MCMC resolves `source_csv` relative to the repository
  root. Configuration paths are relative rather than workstation paths.
  It exposes `--check-inputs` without sampling or writing a run summary.
- The higher-resolution comparator input check can run before MCMC;
  full fits still require and compare the MCMC input audit. Its wrapper
  exits after checking rather than expecting a completed fit summary.
- Higher-resolution launchers find `caffeinate` only when installed,
  otherwise run Python directly, append timestamped logs, and return a
  failing exit status when the underlying process fails.
- Higher-resolution funnel diagnostics use the actual retained sample
  count in array checks, figure labels, and output metadata. They retain
  the same five-chain protocol and geometry calculations.
- Mesh reconstruction uses the published original inputs and vendored
  package under `Experiments/`, and excludes the obsolete demo sampling
  configuration. Plot caches are placed inside the experiment folder.
  A new mesh construction manifest is written on rebuild.

Historical CSV/JSON output tables are isolated under `reference_results/`.
Workstation directory prefixes in their metadata were removed, and text
line endings were normalized. Their saved model/input hashes still refer
to the original runs. Historical source hashes describe the original
executed wrappers, before the portability changes listed above; the root
bundle manifest describes the curated wrappers. Some original-output
manifests refer to large arrays or figures intentionally not distributed.
Do not interpret those references as promises that every original output
is included.

The full original `source_snapshot` copies of the four standard runs are
redundant with the standard vendored packages and are omitted. The
higher-resolution runtime snapshots are necessary and retained. Unused
archival helper copies within those snapshots are omitted. Original
mesh metadata are construction records and may say `sampling_run=false`;
completed inference is documented separately in reference result summaries.

Large posterior arrays, adaptation/checkpoint matrices, sampling segments,
derived station return-level arrays, logs, monitor records, and caches
are excluded. Archived manuscripts, canceled validation projects, and the
third-party R SpatialGEV source tree are outside this bundle's scope.

`environment.json` distinguishes packages recorded by the original runs
from package versions observed during curation. Pinned direct requirements
do not guarantee identical transitive dependencies or system libraries.
Bitwise model fingerprints include modal eigenvectors and may differ
across numerical platforms even when the statistical model is unchanged.
