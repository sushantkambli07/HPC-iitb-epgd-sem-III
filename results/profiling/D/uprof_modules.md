| Library | Module | CPU s | IPC | % br. mispred. | % L1D miss | Retiring % | Front-end % | BE memory % | DRAM refills PTI |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CPython interpreter | python313.dll | 12.39 | 2.38 | 0.87 | 1.91 | 34.04 | 39.48 | 19.74 | 0.28 |
| NumPy core | _multiarray_umath | 12.13 | 2.99 | 0.93 | 3.22 | 40.03 | 29.59 | 17.69 | 0.21 |
| sklearn trees: sort | _sorting | 10.08 | 1.15 | 10.99 | 0.04 | 14.18 | 43.95 | 0.99 | 0.01 |
| OpenCV | cv2.pyd | 8.03 | 2.56 | 0.71 | 3.51 | 32.03 | 41.73 | 10.60 | 0.02 |
| scikit-image texture (LBP) | _texture | 5.79 | 4.02 | 0.26 | 0.08 | 57.29 | 31.19 | 1.42 | 0.00 |
| sklearn trees: split criterion | _criterion | 4.50 | 3.94 | 0.18 | 0.68 | 53.67 | 9.02 | 5.50 | 0.00 |
| Windows kernel calls (ntdll) | ntdll.dll | 3.20 | 1.69 | 0.96 | 3.85 | 26.29 | 36.64 | 24.17 | 0.30 |
| C runtime (ucrtbase) | ucrtbase.dll | 3.03 | 3.23 | 0.96 | 0.88 | 45.47 | 22.24 | 6.97 | 0.06 |
| SciPy ndimage | _nd_image | 2.26 | 5.29 | 0.05 | 0.65 | 67.58 | 14.69 | 8.24 | 0.11 |
| Pillow | _imaging | 1.04 |  |  |  |  |  |  | 0.11 |
| sklearn trees: partitioner | _partitioner |  | 1.80 | 1.34 | 3.71 | 23.65 | 13.04 | 32.58 |  |
