# Coding Style & Architecture Rules

Write clean, readable, procedural C++17 code that looks like it was written by a strong competitive programmer / systems engineer.

1. **No OOP & No Templates:** Do NOT use `class`, `public`/`private`, inheritance, virtual functions, `template<...>`, or `constexpr` metaprogramming. Use plain `struct`s for data and free functions.
2. **Namespace:** Use `using namespace std;` in `.cpp` files to avoid `std::` clutter.
3. **Simple Data Structures:** Store images as flat `vector<float>` (`row * width + col`) and 3x3 kernels as `float k[3][3]`.
4. **Readable AVX2:** Keep SIMD code in `src/avx2.cpp` straightforward and well-commented. Explain each intrinsic (`_mm256_set1_ps`, `_mm256_loadu_ps`, `_mm256_fmadd_ps`, `_mm256_storeu_ps`) with brief inline comments so any human can read the loop without guessing.
5. **Modular Split:** Keep each algorithm in its own small file (`scalar.cpp`, `tiled.cpp`, `avx2.cpp`, `avx2_omp.cpp`). Every file should stay under ~120 lines.
6. **Zero External C++ Dependencies:** Only standard C++17 headers, `<immintrin.h>`, and `<omp.h>`.
