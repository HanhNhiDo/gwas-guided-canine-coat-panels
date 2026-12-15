# Docker: download, build and run the reranking pipeline

The published v0.3.0 source package was downloaded, checksum-verified, built and run successfully on Linux amd64 on 2026-12-15. [See the successful workflow](https://github.com/HanhNhiDo/gwas-guided-canine-coat-panels/actions/runs/49478312797) and `research/docker_validation_20261215.json` for evidence. This image requires an x86_64 CPU with AVX2; ARM/Apple Silicon emulation was not tested.

Install Docker Engine on Linux, or Docker Desktop configured for Linux containers on Windows. Download `dog_coat_pipeline-0.3.0.tar.gz` from [release v0.3.0](https://github.com/HanhNhiDo/gwas-guided-canine-coat-panels/releases/tag/v0.3.0). The image installs Python dependencies and downloads the checksum-pinned PLINK2 binary during build; internet access is required for the build. PLINK2 does not need to be installed on the host.

From the directory containing the downloaded source package:

```bash
tar -xzf dog_coat_pipeline-0.3.0.tar.gz
cd dog_coat_pipeline-0.3.0
docker build -t dog-coat:0.3.0 .
docker run --rm dog-coat:0.3.0 --version
```

## Complete synthetic reranking run (Bash)

```bash
mkdir -p docker-work
docker run --rm -v "$PWD/docker-work:/work" dog-coat:0.3.0 study-example --output /work/demo --plink2 /usr/local/bin/plink2
docker run --rm -v "$PWD/docker-work:/work" dog-coat:0.3.0 study-validate --config /work/demo/pipeline.yaml
docker run --rm -v "$PWD/docker-work:/work" dog-coat:0.3.0 study-run --config /work/demo/pipeline.yaml
docker run --rm -v "$PWD/docker-work:/work" dog-coat:0.3.0 study-run --config /work/demo/pipeline.yaml --resume
```

In PowerShell, create the mounted directory with `$work = (New-Item -ItemType Directory -Force docker-work).FullName`, and replace `-v "$PWD/docker-work:/work"` in each command with `-v "${work}:/work"`.

The example output persists on the host under `docker-work/demo/results/nested_cv/evaluation/`, including A/B OOF predictions, metrics, selected panels, decisions, bootstrap intervals and stability. A follows GWAS ordering; B applies Elastic Net reranking. The test checked all 360 dogs, family separation, training-only imputation, 16 reloaded models, exact A/B K50 predictions and all 14 resume checkpoints. Reduced example settings verify software and do not reproduce the full manuscript experiment.

## Your own prepared cohort

```bash
docker run --rm -v "$PWD/docker-work:/work" dog-coat:0.3.0 study-init --output /work/pipeline.yaml
# Place prepared inputs under docker-work/data and edit docker-work/pipeline.yaml.
docker run --rm -v "$PWD/docker-work:/work" dog-coat:0.3.0 study-validate --config /work/pipeline.yaml
docker run --rm -v "$PWD/docker-work:/work" dog-coat:0.3.0 study-run --config /work/pipeline.yaml
```

Use `/usr/local/bin/plink2` (or `plink2`) for `runtime.plink2`. Use container paths such as `/work/data/genotypes`, or paths relative to the mounted YAML. Windows host paths do not exist inside the Linux container. All input files and output directories must be within mounted directories. For input schemas and configuration choices, see [PORTABLE_PIPELINE.md](PORTABLE_PIPELINE.md). Keep synthetic `demo` and real-data output directories separate.
