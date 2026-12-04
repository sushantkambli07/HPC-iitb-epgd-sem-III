# PCM counters per stage

PCM folder `results\profiling\pcm\w3`, run `20261203-191924-run-all-1a8a1f`, sample interval 1.120 s, samples cover 18% of the run. System-wide counters; see the caveats in pcm_stage_join.py.

| stage | wall_s | gflops | dram_gbs | intensity_flop_per_byte | ipc | eff_mhz | util_pct | low_confidence |
|---|---|---|---|---|---|---|---|---|
| train.fit.SVC-RBF | 1419.161 | 2.484 | 0.876 | 2.835 | 2.617 | 4223.478 | 16.969 | False |
| train.evaluate | 23.665 | 2.529 | 0.797 | 3.174 | 2.573 | 4219.713 | 16.259 | False |
| train.save | 0.954 | 1.303 | 0.841 | 1.55 | 2.65 | 4271.272 | 14.353 | True |
| predict.load_model | 0.124 | 1.41 | 0.395 | 3.57 | 2.896 | 4250.597 | 14.581 | True |
| predict.train.read | 47.498 | 2.323 | 0.929 | 2.501 | 2.471 | 4206.449 | 17.776 | False |
| predict.train.infer | 541.771 | 0.824 | 1.587 | 0.519 | 2.428 | 4137.558 | 17.618 | False |
| predict.train.write | 1.115 | 0.024 | 1.527 | 0.016 | 2.723 | 4284.314 | 11.709 | True |
| predict.train.evaluate | 1.415 | 0.022 | 1.357 | 0.016 | 3.056 | 4332.395 | 12.741 | True |
| predict.test.read | 14.339 | 0.026 | 1.393 | 0.019 | 2.847 | 4295.317 | 13.506 | False |
| predict.test.infer | 142.819 | 1.664 | 1.65 | 1.009 | 2.146 | 3974.013 | 22.759 | False |
| predict.test.write | 0.261 | 1.264 | 1.909 | 0.662 | 2.092 | 3632.282 | 20.51 | True |
| predict.grid | 0.034 | 1.264 | 1.909 | 0.662 | 2.092 | 3632.282 | 20.51 | True |
| mark.test | 42.24 | 1.62 | 2.266 | 0.715 | 1.673 | 3692.161 | 24.283 | False |
