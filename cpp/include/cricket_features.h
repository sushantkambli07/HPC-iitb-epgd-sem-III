/*
 * cricket_features - C++/OpenMP port of the hot feature descriptors.
 *
 * Plain C ABI so it can be loaded from Python with ctypes (no pybind11,
 * no Python headers, no OpenCV): any C++17 compiler with OpenMP builds it.
 *
 * Per tile it computes, in this order (the "core" block, 3276 values):
 *   hog (3168) | lbp (28) | hsv_color (57) | stats (7) | gabor (16)
 * edge (9) and shape (5) stay in Python/OpenCV (about 4% of the tile cost);
 * the Python wrapper re-assembles the full 3290-value Sem-1 feature layout.
 */
#ifndef CRICKET_FEATURES_H
#define CRICKET_FEATURES_H

#ifdef _WIN32
#define CF_API __declspec(dllexport)
#else
#define CF_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Number of values written per tile by cf_extract_image. */
CF_API int cf_core_width(void);

/* Library version string. */
CF_API const char* cf_version(void);

/* Max OpenMP threads (0 if built without OpenMP). */
CF_API int cf_max_threads(void);

/*
 * Extract the core descriptors of every tile of one pre-processed image.
 *   gray : H*W doubles in [0,1], row-major (skimage rgb2gray of the resized image)
 *   rgb  : H*W*3 doubles in [0,1], row-major, channel last (resized image)
 *   grid : tiles per side (8 -> 64 tiles, row-major)
 *   out  : grid*grid*cf_core_width() doubles
 *   n_threads : OpenMP threads over tiles (<=0 -> runtime default)
 * Returns 0 on success, negative on invalid arguments.
 */
CF_API int cf_extract_image(const double* gray, const double* rgb, int height, int width,
                            int grid, double* out, int n_threads);

#ifdef __cplusplus
}
#endif
#endif
