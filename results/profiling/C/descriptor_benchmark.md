Images: 20, repeats: 5. Estimated serial cost per image: 382 ms

                 step     scope  median_ms  ms_per_image  share_%
      descriptor: lbp  per tile      1.721       110.163   28.832
descriptor: hsv_color  per tile      1.215        77.757   20.351
      descriptor: hog  per tile      0.985        63.056   16.503
    descriptor: gabor  per tile      0.692        44.314   11.598
resize 800x600 + gray per image     43.854        43.854   11.478
     descriptor: edge  per tile      0.364        23.270    6.090
         decode (PIL) per image      9.230         9.230    2.416
    descriptor: stats  per tile      0.132         8.480    2.219
    descriptor: shape  per tile      0.031         1.958    0.513
