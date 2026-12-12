# AMDE V7 Native Runtime

`amde-v7-native` is the separately distributed Rust/PyO3 extension for AMDE V7. It provides the native AlgIR validation and execution, bounded E-Graph operations, and CPU-first ACR runtime exposed through `_amde_v7_native`.

The crate is CUDA-free. Its optional `wgpu` feature enables experimental device discovery; it does not imply CUDA support or guarantee GPU execution. The Python extension uses the CPython stable ABI (`abi3-py310`) and supports CPython 3.10 through 3.14 on platforms for which a compatible wheel is published.

Install the `amde-automl` Python distribution first, then install the matching `amde-v7-native` wheel built for the same AMDE source release. The Python package can run its documented fallback paths when the extension is unavailable; installing this distribution enables the Rust backend. These distributions are separate and must use matching release versions.

This is an Alpha component. GPU behavior and platforms without published wheels are not qualified by this package description. See the repository's V7 Alpha limitations and qualification report for current evidence.
