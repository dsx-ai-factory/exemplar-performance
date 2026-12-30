# llmb-collector microbenchmark

This proof-of-concept recipe runs `llmb-collector` directly on one allocated compute node. It complements, rather than replaces, the preflight checks in `microbenchmarks/preflight`.

## Run

### Slurm

Install LLMB with the compute-node architecture selected, then run:

```bash
cd "$LLMB_INSTALL"
llmb-run submit -w microbenchmark_llmb_collector --scale 1
```

The report is written to `llmb-collector.json` in the experiment directory created by `llmb-run`.

### Kubernetes

The same `llmb-run` command submits a one-node nvcre WorkloadRun. The collector and capabilities snapshots are shipped in the WorkloadRun's config map, `uv` is installed with `pip` inside the pod, and the report is printed to the pod log (saved to `pod_logs/` in the experiment directory). The pod uses `nvcr.io/nvidia/nemo:26.08.01` by default; set `LLMB_COLLECTOR_IMAGE` to any image with `python3` and `pip`. See [Running microbenchmarks on Kubernetes](../common/README.md).

## Source snapshots

`source_snapshot/` contains unmodified snapshots of separately maintained repositories:

- llmb_collector
- llmb_capabilities

They are included so an LLMB checkout contains the versions tested for that LLMB release, including patch releases, without requiring separately published external package artifacts. Do not develop these packages in this directory; replace each snapshot from an exact upstream tag instead.

The snapshots intentionally preserve the complete small upstream trees, including tests, command configuration, changelogs, locks when present, and licenses. Nested VCS and editor metadata are not part of the snapshots.

The launcher passes both local source trees to `uvx`, so the collector does not resolve `llmb-capabilities` from NVIDIA's internal Python index. PyYAML and build requirements still resolve normally and are cached by uv.

## Runtime environment

The launcher uses the architecture-specific executable installed by `llmb-install`:

```text
$LLMB_INSTALL/bin/$(uname -m)/uvx
```

`uvx` puts ephemeral tool environments and downloaded dependencies in the uv cache. The launcher defaults `UV_CACHE_DIR` to `$LLMB_INSTALL/.cache/uv` so package data is not written under the user's home directory; uv-managed Python installations stay in uv's default, shared location (`uv python dir`). A future `llmb-run` change can centralize this default for every workload.
