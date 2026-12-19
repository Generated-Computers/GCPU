# Contributing to GCPU

Thank you for helping. Bug reports, benchmark results from other GPUs, and pull requests are all welcome.

## Pull requests

- For anything large, open an issue first so we can agree on the scope.
- Keep each pull request small and about one thing.
- Sign off every commit with `git commit -s`. This adds a `Signed-off-by` line, which certifies the
  [Developer Certificate of Origin](https://developercertificate.org/). There is no CLA.
- Contributions are licensed under [Apache 2.0](LICENSE), like the rest of the project.
- The default build is CUDA 12.8 with `ARCH=sm_80`. Support for other GPUs should be opt-in through `ARCH` and should not
  change the default build.

## Tests

- Run `sh scripts/test_cpu.sh` before you submit. It needs no GPU and no model, but it does need `bwrap`.
- If you change GPU code, also say which GPU, driver and CUDA version you tested on, and which tests you ran.

## Benchmark results

Please include the commit, GPU, driver, CUDA and vLLM versions, the exact command, and the raw output. Results that don't
match ours are especially useful.

## Security

Please don't post the details of an exploitable problem in a public issue. Report it privately through
[GitHub's security advisory form](https://github.com/Generated-Computers/GCPU/security/advisories/new) instead.

## Contributors

- [@Lady-Qingyu](https://github.com/Lady-Qingyu): independent [H100 measurements](docs/H100_RESULTS.md) of speed and
  correctness. They showed that our exact-match test compiled its two sides differently, and confirmed the fix.
- [@rodionaustralia-marrahub](https://github.com/rodionaustralia-marrahub): found and fixed
  [a sampler bug](https://github.com/Generated-Computers/GCPU/issues/4) that picked random tokens at temperature > 0.
