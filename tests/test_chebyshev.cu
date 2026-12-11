// Manufactured symmetric systems: positive/negative Laplacian conventions,
// nonzero initial guesses, uneven grids and CUDA graph replay.
#include "../src/ofsolvers.cuh"
#include <cstdio>
#include <cmath>
using namespace gf;
SumBuf& gf::SB() { static SumBuf b; return b; }

int main()
{
    (void)SB(); // allocate reduction scratch before CUDA graph capture
    int fails = 0;
    for (int n : {1, 17, 1031}) for (int sign : {-1, 1}) for (int degree : {1, 3, 4}) {
        std::vector<int> l, u;
        std::vector<double> d(n, sign * 4.0), up, exact(n), b(n), x(n, 0.125);
        for (int i = 0; i + 1 < n; ++i) { l.push_back(i); u.push_back(i + 1); up.push_back(-double(sign)); }
        for (int i = 0; i < n; ++i) exact[i] = 1.0 + std::sin(0.37 * i);
        for (int i = 0; i < n; ++i)
            b[i] = sign * (4 * exact[i] - (i ? exact[i - 1] : 0) - (i + 1 < n ? exact[i + 1] : 0));
        LduAddr addr; addr.build(n, l, u);
        DArray<double> D, U, B, X, invD(n), bound(1), work(n);
        D.upload(d); U.upload(up); B.upload(b); X.upload(x);
        auto A = view(addr, D, U, nullptr);
        GraphCache<int> graphs;
        graphs.run(0, [&] { prepareChebyshev(A, invD, bound); chebyshevSmooth(A, invD, bound, X, B, work, degree, 5, 80); });
        double err = 0;
        const auto first = X.download();
        for (int i = 0; i < n; ++i) err = std::max(err, std::fabs(first[i] - exact[i]));
        // Replay the graph with a different initial guess and the same operator.
        X.zero();
        graphs.run(0, [&] { std::abort(); });
        const auto result = X.download();
        for (int i = 0; i < n; ++i) err = std::max(err, std::fabs(result[i] - exact[i]));
        const double expectedBound = n == 1 ? 1.05 : 1.575;
        const bool ok = err < 1e-11 && std::fabs(bound.download()[0] - expectedBound) < 1e-14;
        fails += !ok;
        std::printf("n=%d sign=%d degree=%d error=%.3e %s\n", n, sign, degree, err, ok ? "PASS" : "FAIL");
    }
    return fails ? 1 : 0;
}
