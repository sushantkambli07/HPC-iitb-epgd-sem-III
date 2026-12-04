# PCM counters per stage

PCM folder `results\profiling\pcm\w3_phase_b`, run `20261204-141226-run-all-fbd812`, sample interval 8.000 s, samples cover 100% of the run. System-wide counters; see the caveats in pcm_stage_join.py.

| stage | wall_s | gflops | dram_gbs | intensity_flop_per_byte | ipc | eff_mhz | util_pct | low_confidence |
|---|---|---|---|---|---|---|---|---|
| extract.train | 176.387 | 9.117 | 5.183 | 1.759 | 1.477 | 3266.507 | 97.874 | False |
| extract.train.write | 2.447 | 7.017 | 6.779 | 1.035 | 1.386 | 3123.902 | 99.782 | True |
| extract.test | 50.94 | 6.55 | 4.906 | 1.335 | 1.418 | 3215.319 | 85.902 | False |
| extract.test.write | 0.475 | 0.021 | 1.079 | 0.019 | 0.747 | 4044.621 | 9.28 | True |
| label.read | 1.351 | 0.021 | 1.079 | 0.019 | 0.747 | 4044.621 | 9.28 | True |
| label.merge | 0.608 | 0.021 | 1.079 | 0.019 | 0.747 | 4044.621 | 9.28 | True |
| label.write | 18.148 | 0.115 | 3.225 | 0.036 | 1.129 | 4056.852 | 21.981 | False |
| train.read | 1.353 | 0.141 | 3.68 | 0.038 | 1.537 | 4097.719 | 28.68 | True |
| train.prepare | 0.367 | 0.129 | 3.436 | 0.038 | 1.498 | 4078.638 | 27.01 | True |
| train.selection | 114.871 | 5.929 | 5.102 | 1.162 | 1.377 | 3044.412 | 82.827 | False |
| train.sampling | 3.909 | 2.203 | 15.233 | 0.145 | 0.884 | 3263.362 | 87.151 | True |
| train.scaling | 0.44 | 2.203 | 15.233 | 0.145 | 0.884 | 3263.362 | 87.151 | True |
| train.pca | 0.072 | 2.203 | 15.233 | 0.145 | 0.884 | 3263.362 | 87.151 | True |
| train.split | 0.022 | 2.203 | 15.233 | 0.145 | 0.884 | 3263.362 | 87.151 | True |
| train.models | 525.217 | 7.291 | 31.837 | 0.229 | 0.705 | 3667.934 | 70.044 | False |
| train.evaluate | 6.789 | 13.737 | 12.369 | 1.111 | 1.806 | 2958.914 | 75.83 | True |
| train.save | 0.622 | 14.05 | 10.655 | 1.319 | 1.902 | 2991.914 | 68.843 | True |
| predict.load_model | 0.054 | 14.05 | 10.655 | 1.319 | 1.902 | 2991.914 | 68.843 | True |
| predict.train.read | 1.713 | 14.05 | 10.655 | 1.319 | 1.902 | 2991.914 | 68.843 | True |
| predict.train.infer | 50.758 | 22.451 | 12.635 | 1.777 | 2.216 | 2768.29 | 91.245 | False |
| predict.train.write | 0.719 | 22.336 | 12.889 | 1.733 | 2.187 | 2715.697 | 94.448 | True |
| predict.train.evaluate | 1.278 | 22.336 | 12.889 | 1.733 | 2.187 | 2715.697 | 94.448 | True |
| predict.test.read | 0.533 | 22.336 | 12.889 | 1.733 | 2.187 | 2715.697 | 94.448 | True |
| predict.test.infer | 12.795 | 17.944 | 11.653 | 1.54 | 2.046 | 2789.91 | 91.768 | True |
| predict.test.write | 0.164 | 7.539 | 9.061 | 0.832 | 1.594 | 3033.932 | 88.388 | True |
| predict.grid | 0.023 | 0.025 | 7.276 | 0.003 | 1.237 | 3227.464 | 86.7 | True |
| mark.test | 5.862 | 0.025 | 7.276 | 0.003 | 1.237 | 3227.464 | 86.7 | True |
