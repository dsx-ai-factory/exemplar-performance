# Spectrum-X networking

See [NVIDIA Spectrum-X](https://www.nvidia.com/en-us/networking/spectrumx/) for supported hardware and deployment resources. Use the deployment guidance for your installed Spectrum-X release to configure the fabric before benchmarking.

Run the [preflight check](../../microbenchmarks/preflight/README.md) to catch node and network configuration issues. On Slurm, then run the [Spectrum-X NCCL profile](../../microbenchmarks/nccl/README.md#spectrum-x-nccl-profile) on at least two nodes to test communication over the fabric.
