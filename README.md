# simd-margin

Standalone on-chain Black-76 + sticky-strike SVI options portfolio margin benchmark comparing scalar sBPF vs SIMD-0714 (`svm-intrinsics`, 16 × 512-bit vector registers via `CALL_IMM src=2`, strikes-in-lanes SoA) on `soundsonacid/seashell` (`src2`).

## Reproduce

```bash
cd /home/ubuntu/dev/simd-margin
(cd program && cargo +nightly build-sbpf --offline)
RUST_LOG=error taskset -c 12 cargo run --release --offline
```
