# NVCR documentation

Start with the path that matches your machine. Every guide begins by explaining
what it is for before asking you to run commands.

## Start here

- [Linux native run](../README.md#run-nvcr-on-linux): the default installed
  encode/decode path.
- [First run](first-run.md): Docker on Linux, Docker Desktop on Windows, Jetson,
  and CPU-only validation.
- [Installation](installation.md): choose a package or container and record the
  resolved version or image digest.
- [Troubleshooting](troubleshooting.md): solve GPU, runtime, engine, input, and
  container problems.

## Use NVCR

- [Command line](cli.md)
- [FFmpeg and Matroska](ffmpeg.md) (experimental)
- [Docker overview](docker.md)
- [Docker on Linux x86_64](docker-x86_64.md)
- [Docker from Windows](docker-windows.md)
- [Jetson](docker-jetson.md)
- [Compatibility](compatibility.md)
- [Version and identity contracts](version-contract-inventory.md)
- [Model and engine artifacts](dcvcrt-artifacts.md)

## Understand NVCR

- [What NVCR is](identity-and-scope.md)
- [Codec/provider integration status](codec-provider-matrix.md)
- [Long-term vision](NVCR_VISION.md)
- [Architecture](architecture.md)
- [Engine bundle resolution strategy](engine-bundle-resolution.md)
- [Artifact registry strategy](artifact-registry-strategy.md)
- [v2 codec/provider boundary RFC](provider-boundary-v2.md)
- [v2 capability vocabulary](spec/capability-vocabulary-v1.md)
- [C++ API](reference.md)
- [DCVC-RT integration](dcvcrt-integration.md)
- [MLVC integration](mlvc-integration.md) (experimental)
- [Bitstreams and access units](bitstream.md)
- [Elementary-stream specification](spec/nvcr-elementary-stream-v1.md)
- Stream format 1 of [DCVC-RT](spec/dcvc-rt-v1.md) and [DCVC-UF](spec/dcvc-uf-v1.md): what later versions go on reading
- [FP16 pack](spec/fp16-pack.md) and [CUDA bundle](spec/cuda-bundle.md): GPU programs without TensorRT
- [Extension guide](extending-nvcr.md)

## Build, measure, and contribute

- [Building from source](building-from-source.md)
- [Performance and benchmarking](performance.md)
- [Execution results](../results/README.md)
- [Contributing](../CONTRIBUTING.md)
- [Packaging and releases](releasing.md)
- [Project roadmap](../ROADMAP.md)

## Project policies

- [Support](../SUPPORT.md)
- [Security](../SECURITY.md)
- [Citation](../CITATION.cff)
- [Asset distribution](../ASSET_DISTRIBUTION_POLICY.md)
- [Model terms](../MODEL_LICENSES.md)
- [Third-party notices](../THIRD_PARTY_NOTICES.md)
