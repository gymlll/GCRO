# Author-released baseline sources

`baselines.lock.json` is the reviewed source-of-truth for external code provenance.  Running
`scripts/fetch_official_baselines.sh` checks out each repository into `vendor/official/<name>` at an
exact detached commit.  Existing directories are never updated or overwritten: a mismatch stops
the script and must be inspected manually.

Vendoring a source tree does not merge its dependencies into the GCRO environment.  Use
`scripts/create_baseline_envs.sh` to create separate GraphRAG, LightRAG, legacy ToT, and MiniCheck
environments.  Generated `vendor/official/` contents and virtual environments should not be
committed; copy the generated environment freeze files into the eventual run artifacts together
with the lock file and actual model snapshot hashes.

The licenses recorded here cover the source repositories.  In particular, the MiniCheck code
license must not be assumed to cover every separately distributed model weight.
