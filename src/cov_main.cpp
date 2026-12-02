#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <random>

#include "cov_benchmark.h"

using namespace std;

static double draw_signed(mt19937& random) {
    return 2.0 * (random() / static_cast<double>(mt19937::max())) - 1.0;
}

static ReturnMatrix make_returns(int days, int assets) {
    ReturnMatrix returns{days, assets, vector<double>(static_cast<size_t>(days) * assets)};
    mt19937 random(12345);
    for (int day = 0; day < days; ++day) {
        const double market = 0.012 * draw_signed(random);
        double sectors[8];
        for (double& sector : sectors) {
            sector = 0.007 * draw_signed(random);
        }
        double* row = returns.data.data() + static_cast<size_t>(day) * assets;
        for (int asset = 0; asset < assets; ++asset) {
            const double beta = 0.6 + 0.08 * (asset % 11);
            const double drift = 0.0002 * (asset % 5 - 2);
            row[asset] = drift + beta * market + sectors[asset % 8] + 0.010 * draw_signed(random);
        }
    }
    return returns;
}

static void print_header() {
    cout << "OpenMP max threads: " << omp_get_max_threads() << '\n'
         << right << setw(6) << "Days" << setw(8) << "Assets" << setw(8) << "Window"
         << "  " << left << setw(12) << "Algorithm" << right << setw(12) << "Median ms"
         << setw(11) << "GFLOPS" << setw(11) << "Speedup" << setw(15) << "Max Diff" << endl;
}

static void print_result(const CovBenchResult& r) {
    cout << right << setw(6) << r.days << setw(8) << r.assets << setw(8) << r.window
         << "  " << left << setw(12) << r.algo << right << fixed << setprecision(3)
         << setw(12) << r.ms << setprecision(2) << setw(11) << r.gflops
         << setw(10) << r.speedup << 'x' << scientific << setw(15) << r.max_diff << '\n';
}

static bool save_results(const vector<CovBenchResult>& results) {
    error_code error;
    filesystem::create_directories("benchmarks", error);
    if (error) {
        return false;
    }

    ofstream file("benchmarks/cov_results.json");
    if (!file) {
        return false;
    }
    file << setprecision(12) << "[\n";
    for (size_t i = 0; i < results.size(); ++i) {
        const CovBenchResult& r = results[i];
        file << "  {\"algo\": \"" << r.algo << "\", \"days\": " << r.days << ", \"assets\": "
             << r.assets << ", \"window\": " << r.window << ",\n"
             << "   \"ms\": " << r.ms << ", \"gflops\": " << r.gflops << ", \"speedup\": "
             << r.speedup << ", \"max_diff\": " << r.max_diff << '}'
             << (i + 1 < results.size() ? ",\n" : "\n");
    }
    file << "]\n";
    file.close();
    return static_cast<bool>(file);
}

int main() {
    const int panels[][3] = {{1260, 128, 60}, {2520, 256, 60}, {2520, 512, 120}};
    vector<CovBenchResult> results;
    print_header();
    for (const auto& panel : panels) {
        const ReturnMatrix returns = make_returns(panel[0], panel[1]);
        const size_t first = results.size();
        if (!benchmark_cov(returns, panel[2], results)) {
            return 1;
        }
        for (size_t i = first; i < results.size(); ++i) {
            print_result(results[i]);
        }
        cout << flush;
    }
    if (!save_results(results)) {
        cerr << "Could not write benchmarks/cov_results.json\n";
        return 1;
    }
    return 0;
}
