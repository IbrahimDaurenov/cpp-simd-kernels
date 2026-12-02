CXX = g++
CPPFLAGS = -Iinclude
CXXFLAGS = -std=c++17 -O3 -mavx2 -mfma -fopenmp -Wall -Wextra

OBJECTS = build/main.o build/benchmark.o build/scalar.o build/tiled.o build/avx2.o build/avx2_omp.o
COV_OBJECTS = build/cov_main.o build/cov_benchmark.o build/cov_scalar.o build/cov_avx2.o build/cov_avx2_omp.o
DEPS = $(OBJECTS:.o=.d) $(COV_OBJECTS:.o=.d)

.PHONY: all clean
all: conv2d_bench cov_bench

conv2d_bench: $(OBJECTS)
	$(CXX) $(CXXFLAGS) $(LDFLAGS) -o $@ $(OBJECTS) $(LDLIBS)

cov_bench: $(COV_OBJECTS)
	$(CXX) $(CXXFLAGS) $(LDFLAGS) -o $@ $(COV_OBJECTS) $(LDLIBS)

# Keep the scalar and tiled baselines free of compiler-generated SIMD.
build/scalar.o build/tiled.o build/cov_scalar.o: CXXFLAGS += -fno-tree-vectorize

build/%.o: src/%.cpp | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -MMD -MP -c $< -o $@

build:
	mkdir -p $@

clean:
	$(RM) -r build conv2d_bench cov_bench

-include $(DEPS)
