# Towers built with fm2 vs guided proposals (100 episodes, 8 test-split objects each, K per object = 16 max)

| method | episodes | placed (of offered) | placed/episode (median) | episodes ≥3 placed | 0 placed | attempts per placement | first-try placements | final height m | gain m (median) | min tilt ° mean (median) | towers ≥3° |
|---|---|---|---|---|---|---|---|---|---|---|---|
| guided | 96 | 182 / 486 | 1.90 (1) | 29 | 29 | 29.16 (5307/182) | 107 | 0.540 | 0.282 (0.086) | 9.2 (4.5) | 56 |
| guided_raw | 96 | 195 / 497 | 2.03 (1) | 34 | 28 | 28.51 (5559/195) | 78 | 0.529 | 0.270 (0.089) | 8.4 (3.6) | 55 |
| model_top | 96 | 287 / 571 | 2.99 (3) | 56 | 10 | 18.23 (5233/287) | 173 | 0.688 | 0.429 (0.247) | 4.2 (1.0) | 29 |
| model | 96 | 301 / 564 | 3.14 (3) | 55 | 10 | 17.03 (5127/301) | 162 | 0.673 | 0.415 (0.261) | 4.9 (1.4) | 35 |

Paired over episodes both methods finished (bootstrap 95% CI of the mean difference):

- model − guided, n_acc: +1.240 [+0.906, +1.604] (n=96; model more on 54, fewer on 10, tied 32)
- model − guided, gain: +0.133 [+0.037, +0.230] (n=96)
- model − guided, tilt_min: -4.307 [-6.276, -2.477] (n=96)
- model − guided_raw, n_acc: +1.104 [+0.771, +1.458] (n=96; model more on 51, fewer on 6, tied 39)
- model − guided_raw, gain: +0.144 [+0.053, +0.233] (n=96)
- model − guided_raw, tilt_min: -3.518 [-5.558, -1.632] (n=96)
- model_top − guided, n_acc: +1.094 [+0.740, +1.479] (n=96; model_top more on 52, fewer on 13, tied 31)
- model_top − guided, gain: +0.148 [+0.048, +0.248] (n=96)
- model_top − guided, tilt_min: -4.976 [-7.015, -3.090] (n=96)
- model − model_top, n_acc: +0.146 [-0.062, +0.354] (n=96; model more on 24, fewer on 16, tied 56)
- model − model_top, gain: -0.014 [-0.082, +0.042] (n=96)
- model − model_top, tilt_min: +0.668 [+0.010, +1.464] (n=96)
- guided − guided_raw, n_acc: -0.135 [-0.375, +0.083] (n=96; guided more on 17, fewer on 21, tied 58)
- guided − guided_raw, gain: +0.011 [-0.026, +0.052] (n=96)
- guided − guided_raw, tilt_min: +0.789 [-0.844, +2.481] (n=96)

Attempt outcomes (all simulated proposals):

outcomes    accepted  blew_up  error:FatalError  new_fell  proposal_collides  tower_moved  unrested
method                                                                                             
guided           182        4                 0      1086                107         2268      1660
guided_raw       195        0                 1      1100                114         2374      1775
model            301        4                 0       743                469         1990      1620
model_top        287        2                 0       673                119         2230      1922

Final-tower min tilt (deg) by number placed on the base (5 = 5 or more):

        count                            median                              mean                           
method guided guided_raw model model_top guided guided_raw model model_top guided guided_raw model model_top
placed                                                                                                      
0.0        29         28    10        10   12.3       12.8  10.8      10.8   15.9       16.3  13.2      13.2
1.0        23         23    21        18    2.9        3.2   2.2       3.1    9.6        8.7   7.6       7.8
2.0        15         11    10        12    6.0        3.2   1.5       1.0    7.6        4.4   7.1       4.8
3.0         9         11    12        16    2.2        0.9   1.5       0.8    4.9        2.2   2.1       1.7
4.0         8          7    14        18    0.7        6.7   0.8       0.8    2.9        6.2   1.5       1.5
5.0        12         16    29        22    0.7        1.1   0.8       0.7    1.7        2.3   2.1       0.9

Not finished: {('guided', 'base_unrested'): 4, ('guided_raw', 'base_unrested'): 4, ('model', 'base_unrested'): 4, ('model_top', 'base_unrested'): 4}
