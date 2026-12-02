# SIMD convolution and rolling covariance benchmarks

**[Live Interactive Demo (GitHub Pages)](https://ibrahimdaurenov.github.io/cpp-simd-kernels/demo/)** — Interactive 2D image convolution kernel sandbox & real-market rolling covariance heatmap.

The C++17 benchmarks compare scalar, AVX2/FMA, and OpenMP implementations on deterministic synthetic inputs for reproducible throughput measurements. `conv2d_bench` processes images up to 4K, and `cov_bench` uses return panels up to 512 assets × 2,520 days.

The rolling covariance heatmap in `demo/index.html` uses historical daily log returns from Yahoo Finance from `2025-04-30` through `2026-12-01`. It covers 20 tickers across four sectors (Tech, Finance, Energy & Industrials, and Defensive & Macro Hedges). Open the demo locally to use its embedded returns and benchmark measurements.

## Build and run

Use GNU Make and `g++` with C++17 and OpenMP support on an x86-64 CPU with AVX2 and FMA. The Makefile uses `-O3 -mavx2 -mfma -fopenmp` and disables compiler auto-vectorization for the scalar baselines and the tiled convolution variant.

```sh
make -j
./conv2d_bench
./cov_bench
python3 benchmarks/plot_benchmarks.py  # Requires Matplotlib
python3 benchmarks/fetch_real_returns.py  # Requires yfinance and network access
make clean
```

The runs update `benchmarks/results.json` and `benchmarks/cov_results.json`. Set `OMP_NUM_THREADS` to control the OpenMP thread limit. Each reported runtime is the median of five timed runs after one warmup. The tables below use the checked-in measurements from an Intel Core Ultra 5 125H with GCC 13.3 and an OpenMP limit of 18 threads.

## 2D image convolution

The 3 × 3 kernels operate on row-major `float32` grayscale images with zero padding. The tiled version traverses 256 × 32 blocks to improve cache locality. AVX2 broadcasts the kernel weights and processes eight adjacent output pixels per vector, with a scalar tail. OpenMP distributes output rows. Every optimized result is checked against scalar at a tolerance of `1e-4`.

The table shows Gaussian blur measurements. Sobel X and sharpen are included in the [complete results](benchmarks/results.json).

| Resolution | Implementation | Median ms | MPixels/s | Speedup |
|---|---|---:|---:|---:|
| 512 × 512 | Scalar | 0.437 | 600.5 | 1.00× |
| 512 × 512 | Tiled | 0.423 | 620.2 | 1.03× |
| 512 × 512 | AVX2 | 0.098 | 2,688.5 | 4.48× |
| 512 × 512 | AVX2 + OpenMP | 0.199 | 1,318.5 | 2.20× |
| 1080p | Scalar | 3.451 | 600.8 | 1.00× |
| 1080p | Tiled | 3.431 | 604.4 | 1.01× |
| 1080p | AVX2 | 0.915 | 2,265.4 | 3.77× |
| 1080p | AVX2 + OpenMP | 0.581 | 3,568.2 | 5.94× |
| 4K | Scalar | 13.606 | 609.6 | 1.00× |
| 4K | Tiled | 13.607 | 609.6 | 1.00× |
| 4K | AVX2 | 4.210 | 1,970.3 | 3.23× |
| 4K | AVX2 + OpenMP | 1.701 | 4,875.3 | 8.00× |

![Grouped bars comparing convolution runtime, throughput, and speedup for Gaussian blur at three resolutions](benchmarks/conv2d_speedup.png)

## Rolling covariance

For each window, the benchmark computes the full symmetric `double` sample covariance matrix using a divisor of `window − 1`. Pre-centering into an asset-major buffer makes each dot product contiguous. The kernel computes the upper triangle, mirrors it, and uses four-wide AVX2 FMA. OpenMP distributes windows. The timed sweeps batch output to bound memory, and GFLOPS counts the multiply-add work in upper-triangle dot products. Each optimized result is checked against scalar at `1e-11`.

The 512-asset panel ran in **16.45 s** with scalar and **1.37 s** with AVX2 + OpenMP, a **12.01×** speedup. [Exact timings and errors](benchmarks/cov_results.json)

| Assets | Days | Window | Implementation | Median ms | GFLOPS | Speedup |
|---:|---:|---:|---|---:|---:|---:|
| 128 | 1,260 | 60 | Scalar | 290.942 | 4.09 | 1.00× |
| 128 | 1,260 | 60 | AVX2 | 77.629 | 15.33 | 3.75× |
| 128 | 1,260 | 60 | AVX2 + OpenMP | 36.468 | 32.63 | 7.98× |
| 256 | 2,520 | 60 | Scalar | 2,370.778 | 4.10 | 1.00× |
| 256 | 2,520 | 60 | AVX2 | 499.432 | 19.45 | 4.75× |
| 256 | 2,520 | 60 | AVX2 + OpenMP | 249.510 | 38.94 | 9.50× |
| 512 | 2,520 | 120 | Scalar | 16,450.005 | 4.60 | 1.00× |
| 512 | 2,520 | 120 | AVX2 | 5,598.385 | 13.52 | 2.94× |
| 512 | 2,520 | 120 | AVX2 + OpenMP | 1,369.594 | 55.25 | 12.01× |

![Grouped bars comparing covariance GFLOPS and speedup for 128, 256, and 512 assets](benchmarks/cov_speedup.png)
