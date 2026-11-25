# Profile: baseline vs optimised

* before: `results\full\ryzen-3500u\base\runs\20261125-091616-run-all-6a371f\run.json`
* after: `results\full\ryzen-3500u\opt\runs\20261125-101912-run-all-063289\run.json`

| Stage group | Baseline (s) | Optimised (s) | Speed-up | Share of optimised run |
|---|---:|---:|---:|---:|
| Feature extraction | 529.6 | 67.8 | 7.82x | 10% |
| Table I/O (write + read) | 445.2 | 11.7 | 37.96x | 2% |
| Feature selection (RFE) | 336.0 | 112.4 | 2.99x | 17% |
| Model CV + fit | 257.3 | 365.1 | 0.70x | 55% |
| Predict + evaluate | 83.1 | 87.6 | 0.95x | 13% |
| Other (label, mark, save ...) | 22.3 | 23.4 | 0.95x | 4% |
| **Total** | **1673.4** | **668.0** | **2.51x** | 100% |
