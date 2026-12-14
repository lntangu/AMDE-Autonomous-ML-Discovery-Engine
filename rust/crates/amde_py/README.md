# AMDE V7 Native Runtime (`amde-v7-native`)

`amde-v7-native` (`7.1.0`) is the separately distributed Rust/PyO3 native extension for AMDE V7.1 Stable. It provides native AlgIR validation and execution, bounded E-Graph operations, and the CPU-first ACR runtime exposed through `_amde_v7_native`.

The crate is strictly CUDA-free. Its optional `wgpu` feature enables experimental device discovery; device detection does not imply CUDA support or guarantee GPU execution. The Python extension uses the CPython stable ABI (`abi3-py310`) and supports CPython 3.10 through 3.14 on platforms for which a compatible wheel is published (Windows AMD64 and Linux x86_64).

Install `amde-automl==7.1.0` and optionally install the matching `amde-v7-native==7.1.0` distribution (`pip install amde-automl==7.1.0 amde-v7-native==7.1.0`). When this extension is not installed, `amde-automl` automatically runs its documented pure-Python fallback paths. These distributions are packaged separately and must use matching release versions (`7.1.0`).

GPU workloads and platforms without published wheels remain outside the Stable wheel guarantee; see the repository's [`AMDE_7.1.0_RELEASE_NOTES.md`](https://github.com/lntangu/AMDE-Autonomous-ML-Discovery-Engine/blob/release-amde-automl/docs/releases/AMDE_7.1.0_RELEASE_NOTES.md) for current verification scope and limitations.
