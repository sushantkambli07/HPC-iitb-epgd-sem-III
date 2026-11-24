// cricket_features.cpp - C++/OpenMP port of the hot Sem-1 tile descriptors.
//
// Each function reproduces the numerical behaviour of the library call used
// in src/cricket_detector/features/descriptors.py (scikit-image / NumPy /
// OpenCV), including NumPy's pairwise summation, histogram binning, Python-
// style modulo and percentile interpolation, so the C++ features match the
// Python baseline to ~1e-12 (verified by cpp/tests/test_parity.py).
//
// Parallelism: OpenMP over the 64 tiles of an image (tiles are independent).
//
// v1.1 single-thread optimisations (see cpp/README.md, "Optimisations"):
//   lbp   - interpolation positions/weights precomputed per row and column,
//           zero-padded tile instead of bounds checks (bit-identical, ~2.8x)
//   stats - nth_element for the 8 order statistics instead of a full sort
//           (bit-identical, ~2.9x)
//   gabor - SIMD-friendly FFT passes over whole rows with a transpose in
//           between, inverse restricted to the columns read, per-thread
//           buffers (results within ~1e-14 relative of v1.0, ~1.8x)

#include "cricket_features.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kEps = 1e-7;

// ---- descriptor sizes (feature contract, 100 x 75 tile) -------------------
constexpr int kHogOrient = 9, kHogCell = 8, kHogBlock = 2;
constexpr int kHogSize = 3168;
constexpr int kLbpSize = 28;      // (8+2) + (16+2)
constexpr int kHsvBins = 16;
constexpr int kHsvSize = 57;      // 48 hist + 9 moments
constexpr int kStatsSize = 7;
constexpr int kGaborSize = 16;    // 4 thetas x 2 freqs x (mean, std)
constexpr int kCoreWidth = kHogSize + kLbpSize + kHsvSize + kStatsSize + kGaborSize;  // 3276

// ---- NumPy-compatible helpers ---------------------------------------------

// numpy's pairwise summation (umath loops: blocks of 128, 8 accumulators).
double pairwise_sum(const double* a, std::size_t n) {
    if (n < 8) {
        double res = 0.0;
        for (std::size_t i = 0; i < n; ++i) res += a[i];
        return res;
    }
    if (n <= 128) {
        double r[8];
        for (int j = 0; j < 8; ++j) r[j] = a[j];
        std::size_t i = 8;
        for (; i < n - (n % 8); i += 8)
            for (int j = 0; j < 8; ++j) r[j] += a[i + j];
        double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; ++i) res += a[i];
        return res;
    }
    std::size_t n2 = n / 2;
    n2 -= n2 % 8;
    return pairwise_sum(a, n2) + pairwise_sum(a + n2, n - n2);
}

double np_sum(const std::vector<double>& v) { return 0.0 + pairwise_sum(v.data(), v.size()); }
double np_mean(const std::vector<double>& v) { return np_sum(v) / static_cast<double>(v.size()); }

double np_std(const std::vector<double>& v, std::vector<double>& scratch) {
    const double m = np_mean(v);
    scratch.resize(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) {
        const double d = v[i] - m;
        scratch[i] = d * d;
    }
    return std::sqrt(np_sum(scratch) / static_cast<double>(v.size()));
}

// Python / NumPy floating remainder (result has the sign of b).
double np_remainder(double a, double b) {
    double mod = std::fmod(a, b);
    if (mod != 0.0) {
        if ((b < 0) != (mod < 0)) mod += b;
    } else {
        mod = std::copysign(0.0, b);
    }
    return mod;
}

// numpy.histogram fast path for equal bins over [lo, hi] (edges exact: k/n*(hi-lo)).
void np_histogram(const double* x, std::size_t n, int bins, double lo, double hi, long long* counts) {
    std::vector<double> edges(bins + 1);
    const double step = (hi - lo) / bins;
    for (int k = 0; k <= bins; ++k) edges[k] = lo + k * step;  // matches linspace for these ranges
    edges[bins] = hi;
    for (int k = 0; k < bins; ++k) counts[k] = 0;
    const double denom = hi - lo;
    for (std::size_t i = 0; i < n; ++i) {
        const double v = x[i];
        if (!(v >= lo && v <= hi)) continue;
        long long idx = static_cast<long long>(((v - lo) / denom) * bins);
        if (idx == bins) idx -= 1;
        if (v < edges[idx]) idx -= 1;
        if (idx != bins - 1 && v >= edges[idx + 1]) idx += 1;
        counts[idx] += 1;
    }
}

// numpy._lerp used by percentile(method="linear").
double np_lerp(double a, double b, double t) {
    const double diff = b - a;
    return (t >= 0.5) ? b - diff * (1.0 - t) : a + diff * t;
}

double np_percentile_sorted(const std::vector<double>& s, double q) {
    const double virt = (q / 100.0) * static_cast<double>(s.size() - 1);
    const double prev = std::floor(virt);
    const std::size_t i0 = static_cast<std::size_t>(prev);
    const std::size_t i1 = std::min(i0 + 1, s.size() - 1);
    return np_lerp(s[i0], s[i1], virt - prev);
}

// ---- Tile view --------------------------------------------------------------
struct Tile {
    int h, w;
    std::vector<double> gray;   // h*w, [0,1]
    std::vector<double> rgb;    // h*w*3, [0,1]
    std::vector<uint8_t> u8;    // (gray*255).astype(uint8)
};

// ---- HOG: skimage.feature.hog(orient=9, ppc=8x8, cpb=2x2, L2-Hys) ------------
void hog(const Tile& t, double* out) {
    const int H = t.h, W = t.w;
    std::vector<double> mag(H * W), ori(H * W);
    for (int r = 0; r < H; ++r) {
        for (int c = 0; c < W; ++c) {
            const double gr = (r == 0 || r == H - 1) ? 0.0 : t.gray[(r + 1) * W + c] - t.gray[(r - 1) * W + c];
            const double gc = (c == 0 || c == W - 1) ? 0.0 : t.gray[r * W + c + 1] - t.gray[r * W + c - 1];
            mag[r * W + c] = std::hypot(gc, gr);
            ori[r * W + c] = np_remainder(std::atan2(gr, gc) * (180.0 / kPi), 180.0);
        }
    }
    const int ncr = H / kHogCell, ncc = W / kHogCell;  // 12 x 9
    std::vector<double> hist(ncr * ncc * kHogOrient);
    const float per180 = 180.0f / kHogOrient;
    for (int i = 0; i < kHogOrient; ++i) {
        const float o_start = per180 * (i + 1), o_end = per180 * i;
        for (int cr = 0; cr < ncr; ++cr) {
            for (int cc = 0; cc < ncc; ++cc) {
                float total = 0.f;  // skimage accumulates in float32
                for (int r = cr * kHogCell; r < (cr + 1) * kHogCell; ++r)
                    for (int c = cc * kHogCell; c < (cc + 1) * kHogCell; ++c) {
                        const double o = ori[r * W + c];
                        if (o >= o_start || o < o_end) continue;
                        total += mag[r * W + c];
                    }
                hist[(cr * ncc + cc) * kHogOrient + i] = total / (kHogCell * kHogCell);
            }
        }
    }
    const int nbr = ncr - kHogBlock + 1, nbc = ncc - kHogBlock + 1;  // 11 x 8
    const double eps2 = 1e-5 * 1e-5;
    int k = 0;
    double blk[kHogBlock * kHogBlock * kHogOrient];
    for (int br = 0; br < nbr; ++br) {
        for (int bc = 0; bc < nbc; ++bc) {
            int n = 0;
            for (int a = 0; a < kHogBlock; ++a)
                for (int b = 0; b < kHogBlock; ++b)
                    for (int o = 0; o < kHogOrient; ++o)
                        blk[n++] = hist[((br + a) * ncc + (bc + b)) * kHogOrient + o];
            double ss = 0.0;
            for (int j = 0; j < n; ++j) ss += blk[j] * blk[j];
            double norm = std::sqrt(ss + eps2);
            for (int j = 0; j < n; ++j) blk[j] = std::min(blk[j] / norm, 0.2);
            ss = 0.0;
            for (int j = 0; j < n; ++j) ss += blk[j] * blk[j];
            norm = std::sqrt(ss + eps2);
            for (int j = 0; j < n; ++j) out[k++] = blk[j] / norm;
        }
    }
}

// ---- LBP: skimage local_binary_pattern(method="uniform") + density histogram --
//
// Optimisation (bit-identical to the direct version): the sample position
// r + rp[i] depends only on (row, point) and c + cp[i] only on (column, point),
// so floor/ceil/fractions are precomputed once per tile in small tables instead
// of per pixel. They are computed with exactly the same expressions, so every
// interpolated value is the same double. Out-of-image samples (mode 'C',
// cval 0) read from a zero border, so the inner loop has no bounds checks.
void lbp_scale(const Tile& t, int P, double R, double* out) {
    const int H = t.h, W = t.w;
    constexpr int kPad = 3;  // > max radius (2) rounded up by ceil
    const int PW = W + 2 * kPad;
    std::vector<double> img(static_cast<std::size_t>(H + 2 * kPad) * PW, 0.0);
    for (int r = 0; r < H; ++r)
        for (int c = 0; c < W; ++c) img[(r + kPad) * PW + c + kPad] = t.u8[r * W + c];

    std::vector<double> rp(P), cp(P);
    for (int i = 0; i < P; ++i) {
        const double ang = (2.0 * kPi * i) / P;
        rp[i] = std::nearbyint((-R * std::sin(ang)) * 1e5) / 1e5;  // np.round(., 5)
        cp[i] = std::nearbyint((R * std::cos(ang)) * 1e5) / 1e5;
    }
    // [point][row] / [point][col] tables: offsets into the padded image + fractions
    std::vector<int> row0(P * H), row1(P * H), col0(P * W), col1(P * W);
    std::vector<double> frac_r(P * H), frac_c(P * W);
    for (int i = 0; i < P; ++i) {
        for (int r = 0; r < H; ++r) {
            const double rr = r + rp[i];
            const long minr = static_cast<long>(std::floor(rr)), maxr = static_cast<long>(std::ceil(rr));
            frac_r[i * H + r] = rr - minr;
            row0[i * H + r] = static_cast<int>(minr + kPad) * PW;
            row1[i * H + r] = static_cast<int>(maxr + kPad) * PW;
        }
        for (int c = 0; c < W; ++c) {
            const double cc = c + cp[i];
            const long minc = static_cast<long>(std::floor(cc)), maxc = static_cast<long>(std::ceil(cc));
            frac_c[i * W + c] = cc - minc;
            col0[i * W + c] = static_cast<int>(minc) + kPad;
            col1[i * W + c] = static_cast<int>(maxc) + kPad;
        }
    }
    const int nb = P + 2;
    std::vector<long long> counts(nb, 0);
    std::vector<int> st(P);
    for (int r = 0; r < H; ++r) {
        for (int c = 0; c < W; ++c) {
            const double center = t.u8[r * W + c];
            for (int i = 0; i < P; ++i) {
                const double dr = frac_r[i * H + r], dc = frac_c[i * W + c];
                const double* top_row = &img[row0[i * H + r]];
                const double* bot_row = &img[row1[i * H + r]];
                const int c0 = col0[i * W + c], c1 = col1[i * W + c];
                const double top = (1 - dc) * top_row[c0] + dc * top_row[c1];
                const double bot = (1 - dc) * bot_row[c0] + dc * bot_row[c1];
                const double v = (1 - dr) * top + dr * bot;
                st[i] = (v - center >= 0) ? 1 : 0;
            }
            int changes = 0;
            for (int i = 0; i < P - 1; ++i) changes += (st[i] != st[i + 1]);
            int code;
            if (changes <= 2) {
                code = 0;
                for (int i = 0; i < P; ++i) code += st[i];
            } else {
                code = P + 1;
            }
            counts[code] += 1;
        }
    }
    const double N = static_cast<double>(H) * W;
    std::vector<double> dens(nb);
    for (int k = 0; k < nb; ++k) dens[k] = (static_cast<double>(counts[k]) / 1.0) / N;  // density=True
    const double s = np_sum(dens) + kEps;
    for (int k = 0; k < nb; ++k) out[k] = dens[k] / s;
}

void lbp(const Tile& t, double* out) {
    lbp_scale(t, 8, 1.0, out);
    lbp_scale(t, 16, 2.0, out + 10);
}

// ---- HSV colour: skimage rgb2hsv + histograms + moments --------------------
void hsv_color(const Tile& t, double* out) {
    const std::size_t n = static_cast<std::size_t>(t.h) * t.w;
    std::vector<double> ch[3];
    for (auto& v : ch) v.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
        const double r = t.rgb[3 * i], g = t.rgb[3 * i + 1], b = t.rgb[3 * i + 2];
        const double v = std::max(r, std::max(g, b));
        const double delta = v - std::min(r, std::min(g, b));
        double s = delta / v;
        if (delta == 0.0) s = 0.0;
        double h = 0.0;
        if (r == v) h = (g - b) / delta;          // later cases overwrite, as in skimage
        if (g == v) h = 2.0 + (b - r) / delta;
        if (b == v) h = 4.0 + (r - g) / delta;
        h = np_remainder(h / 6.0, 1.0);
        if (delta == 0.0) h = 0.0;
        ch[0][i] = h; ch[1][i] = s; ch[2][i] = v;
    }
    long long counts[3 * kHsvBins];
    long long total = 0;
    for (int c = 0; c < 3; ++c) {
        np_histogram(ch[c].data(), n, kHsvBins, 0.0, 1.0, counts + c * kHsvBins);
    }
    for (int k = 0; k < 3 * kHsvBins; ++k) total += counts[k];
    const double denom = static_cast<double>(total) + kEps;
    for (int k = 0; k < 3 * kHsvBins; ++k) out[k] = static_cast<double>(counts[k]) / denom;

    std::vector<double> scratch(n);
    int k = 3 * kHsvBins;
    for (int c = 0; c < 3; ++c) {
        const double m = np_mean(ch[c]);
        out[k++] = m;
        out[k++] = np_std(ch[c], scratch);
        for (std::size_t i = 0; i < n; ++i) {
            const double d = ch[c][i] - m;
            scratch[i] = std::pow(d, 3.0);
        }
        out[k++] = np_sum(scratch) / static_cast<double>(n);
    }
}

// ---- Gray-level statistics -------------------------------------------------
void stats(const Tile& t, double* out) {
    std::vector<double> scratch;
    std::vector<double> s(t.gray);
    const std::size_t n = s.size();
    out[0] = np_mean(t.gray);
    out[1] = np_std(t.gray, scratch);

    // Only 8 order statistics are needed (min, max, and the two neighbours used
    // by the median and each percentile), so instead of a full sort (O(n log n))
    // place exactly those ranks with successive nth_element calls on the
    // still-unordered tail (O(n) overall). Each s[k] then holds the k-th
    // smallest value, i.e. the same element a full sort would put there, so the
    // results are bit-identical.
    auto lower_rank = [n](double q) {
        return static_cast<std::size_t>(std::floor((q / 100.0) * static_cast<double>(n - 1)));
    };
    std::size_t ranks[8] = {0, n - 1, (n - 1) / 2, n / 2, lower_rank(25.0), lower_rank(75.0), 0, 0};
    ranks[6] = std::min(ranks[4] + 1, n - 1);
    ranks[7] = std::min(ranks[5] + 1, n - 1);
    std::sort(std::begin(ranks), std::end(ranks));
    std::size_t lo = 0;
    for (std::size_t k : ranks) {
        if (k < lo) continue;  // duplicate rank, already in place
        std::nth_element(s.begin() + lo, s.begin() + k, s.end());
        lo = k + 1;
    }
    // np_percentile_sorted / the median only read the ranks placed above.
    out[2] = (n % 2) ? s[n / 2] : (s[n / 2 - 1] + s[n / 2]) / 2.0;
    out[3] = np_percentile_sorted(s, 25.0);
    out[4] = np_percentile_sorted(s, 75.0);
    out[5] = s.front();
    out[6] = s.back();
}

// ---- Gabor: cv2.getGaborKernel + cv2.filter2D(CV_64F, BORDER_REFLECT_101) ----
// The correlation is done with a 2-D FFT (like OpenCV does for kernels this
// size): kernel spectra are computed once, each tile needs one forward FFT,
// and two real filter responses are packed into one complex inverse FFT.

// In-place iterative radix-2 complex FFT of length n (power of two) with stride.
struct FFT {
    int n = 0, logn = 0;
    std::vector<double> wr, wi;   // twiddles exp(-2*pi*i*k/n), k < n/2
    std::vector<int> rev;
    explicit FFT(int size) : n(size) {
        while ((1 << logn) < n) ++logn;
        wr.resize(n / 2); wi.resize(n / 2);
        for (int k = 0; k < n / 2; ++k) {
            wr[k] = std::cos(2.0 * kPi * k / n);
            wi[k] = -std::sin(2.0 * kPi * k / n);
        }
        rev.resize(n);
        for (int i = 0; i < n; ++i) {
            int r = 0;
            for (int b = 0; b < logn; ++b) r |= ((i >> b) & 1) << (logn - 1 - b);
            rev[i] = r;
        }
    }
    // inverse -> conjugate twiddles (no 1/n scaling).
    // FFT along the row index of an n x n row-major image, for columns
    // [0, width) at once: the same butterflies as run(), but each one updates
    // `width` contiguous values of two rows. Memory is read in order and the
    // inner loop vectorises (SIMD), instead of one scalar FFT per column with
    // stride-n gathers.
    void run_cols(double* re, double* im, bool inverse, int width) const {
        for (int i = 0; i < n; ++i) {
            const int j = rev[i];
            if (i < j) {
                std::swap_ranges(re + i * n, re + i * n + width, re + j * n);
                std::swap_ranges(im + i * n, im + i * n + width, im + j * n);
            }
        }
        const double sgn = inverse ? -1.0 : 1.0;
        for (int len = 2; len <= n; len <<= 1) {
            const int half = len >> 1, step = n / len;
            for (int i = 0; i < n; i += len) {
                for (int k = 0; k < half; ++k) {
                    const double cr = wr[k * step], ci = sgn * wi[k * step];
                    double* ar = re + (i + k) * n;
                    double* ai = im + (i + k) * n;
                    double* br = ar + half * n;
                    double* bi = ai + half * n;
                    for (int c = 0; c < width; ++c) {
                        const double tr = br[c] * cr - bi[c] * ci;
                        const double ti = br[c] * ci + bi[c] * cr;
                        br[c] = ar[c] - tr; bi[c] = ai[c] - ti;
                        ar[c] += tr;        ai[c] += ti;
                    }
                }
            }
        }
    }
};

constexpr int kFftN = 128;  // >= tile + 2*radius (100+20 rows, 75+20 cols): no wrap-around in the valid region

// dst[c][r] = src[r][c] for r < kFftN, c < cols (row stride kFftN for both).
void transpose_cols(const double* src, double* dst, int cols) {
    constexpr int N = kFftN, B = 16;  // 16x16 blocks keep both sides in L1
    for (int r0 = 0; r0 < N; r0 += B)
        for (int c0 = 0; c0 < cols; c0 += B) {
            const int c1 = std::min(c0 + B, cols);
            for (int r = r0; r < r0 + B; ++r)
                for (int c = c0; c < c1; ++c) dst[c * N + r] = src[r * N + c];
        }
}

// 2-D FFTs on kFftN x kFftN complex planes (re/im, row-major). Both passes use
// the vectorised FFT::run_cols with a transpose in between, so the spectrum is
// kept TRANSPOSED: spec[v][u] (v = frequency along x, u = along y). Kernel and
// image spectra use the same layout, so the element-wise products are unchanged.
//
// forward_t: input img[y][x], non-zero only for y < rows, x < cols. Zero
//            columns stay zero through the first pass, so it runs on `cols` only.
//            `re`/`im` are overwritten; result in `tre`/`tim` (transposed).
void fft2d_forward_t(const FFT& f, double* re, double* im, double* tre, double* tim, int cols) {
    f.run_cols(re, im, false, cols);            // along y  -> [u][x]
    transpose_cols(re, tre, cols);              //          -> [x][u] (rows x >= cols are zero)
    transpose_cols(im, tim, cols);
    for (int x = cols; x < kFftN; ++x) {
        std::fill_n(tre + x * kFftN, kFftN, 0.0);
        std::fill_n(tim + x * kFftN, kFftN, 0.0);
    }
    f.run_cols(tre, tim, false, kFftN);         // along x  -> [v][u]
}

// inverse_t: input spectrum spec[v][u] (overwritten); writes img[y][x] for
// x < out_cols into `ore`/`oim` (no 1/N^2 scaling). Only the out_cols columns
// that are read are transposed and transformed in the second pass.
void fft2d_inverse_t(const FFT& f, double* re, double* im, double* ore, double* oim, int out_cols) {
    f.run_cols(re, im, true, kFftN);            // along v  -> [x][u]
    for (int x = 0; x < out_cols; ++x)          // rows x < out_cols -> [u][x]
        for (int u = 0; u < kFftN; ++u) {
            ore[u * kFftN + x] = re[x * kFftN + u];
            oim[u * kFftN + x] = im[x * kFftN + u];
        }
    f.run_cols(ore, oim, true, out_cols);       // along u  -> [y][x]
}

struct GaborBank {
    static constexpr int K = 21, R = 10;
    std::vector<std::vector<double>> kernels;      // 8 kernels, K*K, OpenCV layout
    std::vector<std::vector<double>> spec_re, spec_im;  // conj(FFT(zero-padded kernel))
    FFT fft{kFftN};
    GaborBank() {
        const double thetas[4] = {0.0, kPi / 4, kPi / 2, 3 * kPi / 4};
        const double freqs[2] = {0.1, 0.2};
        const double sigma = 5.0, gamma = 0.5, psi = 0.0;
        for (double th : thetas) {
            for (double f : freqs) {
                const double lambd = 10.0 / f;
                const double sx = sigma, sy = sigma / gamma;
                const double c = std::cos(th), s = std::sin(th);
                const double ex = -0.5 / (sx * sx), ey = -0.5 / (sy * sy);
                const double cscale = kPi * 2 / lambd;
                std::vector<double> k(K * K);
                for (int y = -R; y <= R; ++y)
                    for (int x = -R; x <= R; ++x) {
                        const double xr = x * c + y * s;
                        const double yr = -x * s + y * c;
                        const double v = 1.0 * std::exp(ex * xr * xr + ey * yr * yr) * std::cos(cscale * xr + psi);
                        k[(R - y) * K + (R - x)] = v;
                    }
                std::vector<double> re(kFftN * kFftN, 0.0), im(kFftN * kFftN, 0.0);
                std::vector<double> tre(kFftN * kFftN), tim(kFftN * kFftN);
                for (int i = 0; i < K; ++i)
                    for (int j = 0; j < K; ++j) re[i * kFftN + j] = k[i * K + j];
                fft2d_forward_t(fft, re.data(), im.data(), tre.data(), tim.data(), K);
                re.swap(tre);
                im.swap(tim);
                for (auto& v : im) v = -v;  // conjugate -> correlation
                kernels.push_back(std::move(k));
                spec_re.push_back(std::move(re));
                spec_im.push_back(std::move(im));
            }
        }
    }
};

inline int reflect101(int p, int n) {
    if (p < 0) return -p;
    if (p >= n) return 2 * n - 2 - p;
    return p;
}

void gabor(const Tile& t, const GaborBank& bank, double* out) {
    const int H = t.h, W = t.w, R = GaborBank::R, N = kFftN;
    const int PH = H + 2 * R, PW = W + 2 * R;
    // Per-thread work planes (128 KB each), reused across tiles instead of
    // allocating ~1 MB per tile.
    thread_local std::vector<double> bre(N * N), bim(N * N), are(N * N), aim(N * N), pre(N * N),
        pim(N * N), ore(N * N), oim(N * N);

    // forward FFT of the reflect-101 padded uint8 tile (spectrum ends up in are/aim, transposed)
    std::fill(bre.begin(), bre.end(), 0.0);
    std::fill(bim.begin(), bim.end(), 0.0);
    for (int y = 0; y < PH; ++y)
        for (int x = 0; x < PW; ++x)
            bre[y * N + x] = t.u8[reflect101(y - R, H) * W + reflect101(x - R, W)];
    fft2d_forward_t(bank.fft, bre.data(), bim.data(), are.data(), aim.data(), PW);

    std::vector<double> r1(H * W), r2(H * W), scratch;
    const double scale = 1.0 / (static_cast<double>(N) * N);
    int k = 0;
    for (std::size_t kk = 0; kk < bank.kernels.size(); kk += 2) {
        const double *k1r = bank.spec_re[kk].data(), *k1i = bank.spec_im[kk].data();
        const double *k2r = bank.spec_re[kk + 1].data(), *k2i = bank.spec_im[kk + 1].data();
        for (int i = 0; i < N * N; ++i) {
            // P1 = A*K1, P2 = A*K2 (both Hermitian -> real responses); pack P1 + i*P2
            const double p1r = are[i] * k1r[i] - aim[i] * k1i[i];
            const double p1i = are[i] * k1i[i] + aim[i] * k1r[i];
            const double p2r = are[i] * k2r[i] - aim[i] * k2i[i];
            const double p2i = are[i] * k2i[i] + aim[i] * k2r[i];
            pre[i] = p1r - p2i;
            pim[i] = p1i + p2r;
        }
        fft2d_inverse_t(bank.fft, pre.data(), pim.data(), ore.data(), oim.data(), W);
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) {
                r1[y * W + x] = ore[y * N + x] * scale;
                r2[y * W + x] = oim[y * N + x] * scale;
            }
        out[k++] = np_mean(r1);
        out[k++] = np_std(r1, scratch);
        out[k++] = np_mean(r2);
        out[k++] = np_std(r2, scratch);
    }
}

const GaborBank& gabor_bank() {
    static const GaborBank bank;  // built once (the Python baseline rebuilds per tile)
    return bank;
}

}  // namespace

extern "C" {

CF_API int cf_core_width(void) { return kCoreWidth; }

CF_API const char* cf_version(void) { return "cricket_features 1.1.0"; }

CF_API int cf_max_threads(void) {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 0;
#endif
}

CF_API int cf_extract_image(const double* gray, const double* rgb, int height, int width, int grid,
                            double* out, int n_threads) {
    if (!gray || !rgb || !out || height <= 0 || width <= 0 || grid <= 0) return -1;
    const int th = height / grid, tw = width / grid;
    if (th < 2 * kHogCell || tw < 2 * kHogCell) return -2;
    const GaborBank& bank = gabor_bank();
    const int n_tiles = grid * grid;
#ifdef _OPENMP
    if (n_threads <= 0) n_threads = omp_get_max_threads();
#pragma omp parallel for schedule(dynamic, 1) num_threads(n_threads)
#endif
    for (int idx = 0; idx < n_tiles; ++idx) {
        const int ti = idx / grid, tj = idx % grid;
        Tile t;
        t.h = th; t.w = tw;
        t.gray.resize(th * tw); t.rgb.resize(th * tw * 3); t.u8.resize(th * tw);
        for (int r = 0; r < th; ++r)
            for (int c = 0; c < tw; ++c) {
                const std::size_t src = static_cast<std::size_t>(ti * th + r) * width + (tj * tw + c);
                const double g = gray[src];
                t.gray[r * tw + c] = g;
                t.u8[r * tw + c] = static_cast<uint8_t>(g * 255);  // numpy astype(uint8) truncation
                for (int ch = 0; ch < 3; ++ch) t.rgb[(r * tw + c) * 3 + ch] = rgb[src * 3 + ch];
            }
        double* o = out + static_cast<std::size_t>(idx) * kCoreWidth;
        hog(t, o);
        lbp(t, o + kHogSize);
        hsv_color(t, o + kHogSize + kLbpSize);
        stats(t, o + kHogSize + kLbpSize + kHsvSize);
        gabor(t, bank, o + kHogSize + kLbpSize + kHsvSize + kStatsSize);
    }
    (void)n_threads;
    return 0;
}

}  // extern "C"
