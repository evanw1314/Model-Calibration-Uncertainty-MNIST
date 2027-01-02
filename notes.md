12.27.26

The model's accuracy vs. confidence should both be high on a clean MNIST, lower accuracy and high confidence on a rotated MNIST, and around 10% accuracy and high confidence on a Fashion-MNIST.

On clean MNIST images, we would use temperature scaling to adjust confidence to match accuracy, and on rotated MNIST and Fashion-MNIST images we would use MC Dropout to check whether the model is guessing before giving an answer.

12.29.26

Dataset                | Accuracy | Mean Conf | Mean Entropy
------------------------------------------------------------
MNIST (clean)          |   0.9755 |    0.9871 |       0.0358
MNIST (rot 15 deg.)    |   0.9257 |    0.9640 |       0.0937
MNIST (rot 30 deg.)    |   0.7269 |    0.9151 |       0.2204
MNIST (rot 45 deg.)    |   0.4263 |    0.8584 |       0.3628
MNIST (rot 60 deg.)    |   0.2366 |    0.8421 |       0.4076
MNIST (rot 90 deg.)    |   0.1118 |    0.8709 |       0.3324
Fashion MNIST          |      N/A |    0.8649 |       0.3547

Trends (as we rotate the image through 15-90 degrees): (1) Accuracy decreases greatly; (2) Confidence decreases, with the lowest confidence being 85% when accuracy is ~10%, meaning a >75% overconfidence gap; classic sign of a dangerous model. (3) Mean Entropy (Uncertainty) increases, but only to ~15% of the maximum (ln(10) = 2.30 nats, curr ~0.35 nats) uncertainty a model could theoretically achieve.

1.1.27

Learned Temp: 1.6381

Dataset                | Accuracy | Mean Conf | Mean Entropy
------------------------------------------------------------
Clean                  |   0.9755 |    0.9730 |       0.0866
Rot. 15 deg.           |   0.9257 |    0.9350 |       0.1868
Rot. 30 deg.           |   0.7269 |    0.8570 |       0.3920
Rot. 45 deg.           |   0.4263 |    0.7740 |       0.6002
Rot. 60 deg.           |   0.2366 |    0.7488 |       0.6698
Rot. 90 deg.           |   0.1118 |    0.7889 |       0.5639

With an introduced temperature scaling operation (divides logits by T before applying softmax), (1) accuracy remains the same, (2) mean confidence goes down, (3) mean entropy goes up (peak confidence drops, causing probability to accumulate in other classes).

1.1.27

Learned Temp: 1.6932

Dataset                | Accuracy | Mean Conf | Mean Entropy |       ECE
------------------------------------------------------------------------
Clean baseline         |   0.9734 |    0.9858 |       0.0386 |    0.0124
Clean dropout          |   0.9752 |    0.9841 |       0.0453 |    0.0089
Clean temp             |   0.9734 |    0.9697 |       0.0960 |    0.0044
Clean mc               |   0.9755 |    0.9709 |       0.0895 |    0.0047
------------------------------------------------------------------------
Rot. 15 deg. baseline  |   0.9260 |    0.9644 |       0.0942 |    0.0384
Rot. 15 deg. dropout   |   0.9313 |    0.9595 |       0.1092 |    0.0282
Rot. 15 deg. temp      |   0.9260 |    0.9313 |       0.2022 |    0.0054
Rot. 15 deg. mc        |   0.9303 |    0.9342 |       0.1885 |    0.0046
------------------------------------------------------------------------
Rot. 30 deg. baseline  |   0.7256 |    0.9132 |       0.2259 |    0.1876
Rot. 30 deg. dropout   |   0.7367 |    0.8997 |       0.2653 |    0.1634
Rot. 30 deg. temp      |   0.7256 |    0.8484 |       0.4184 |    0.1228
Rot. 30 deg. mc        |   0.7342 |    0.8428 |       0.4267 |    0.1086
------------------------------------------------------------------------
Rot. 45 deg. baseline  |   0.4560 |    0.8704 |       0.3352 |    0.4145
Rot. 45 deg. dropout   |   0.4416 |    0.8385 |       0.4245 |    0.3969
Rot. 45 deg. temp      |   0.4560 |    0.7830 |       0.5899 |    0.3270
Rot. 45 deg. mc        |   0.4378 |    0.7560 |       0.6506 |    0.3182
------------------------------------------------------------------------
Rot. 60 deg. baseline  |   0.2578 |    0.8601 |       0.3656 |    0.6023
Rot. 60 deg. dropout   |   0.2603 |    0.8106 |       0.4935 |    0.5506
Rot. 60 deg. temp      |   0.2578 |    0.7659 |       0.6391 |    0.5081
Rot. 60 deg. mc        |   0.2593 |    0.7166 |       0.7519 |    0.4573
------------------------------------------------------------------------
Rot. 90 deg. baseline  |   0.1274 |    0.8722 |       0.3322 |    0.7448
Rot. 90 deg. dropout   |   0.1338 |    0.8254 |       0.4539 |    0.6916
Rot. 90 deg. temp      |   0.1274 |    0.7837 |       0.5844 |    0.6563
Rot. 90 deg. mc        |   0.1334 |    0.7225 |       0.7364 |    0.5891
------------------------------------------------------------------------
Fashion baseline       |      N/A |    0.8477 |       0.3931 |       N/A
Fashion dropout        |      N/A |    0.8129 |       0.4976 |       N/A
Fashion temp           |      N/A |    0.7521 |       0.6607 |       N/A
Fashion mc             |      N/A |    0.7321 |       0.7187 |       N/A
------------------------------------------------------------------------

Trends: (1) While accuracy goes down across the board as we rotate the image, it seems that there is no clear winner; all of the methods seem to be good on one of the datasets, and they are all roughly equivalent in accuracy. (2) Mean confidence also goes down as we rotate the image, but temperature and mc dropout methods reduced the mean confidence the most. (3) The mean entropy increases as we rotate the image, with MC Dropout holding the highest mean entropy (uncertainty in an answer) followed by temperature scaling. (4) ECE goes up as we rotate the image, but MC Dropout consistently holds the lowest ECE under every distribution shift. (5) On an OOD image, the confidence remains high but MC Dropout most consistently spreads out its probabilities. This is important because for example in a medical case where a model requires 80% confidence to proceed, the baseline model would end up proceeding (and failing), but the MC Dropout model would instead have its confidence reduced (down to 73%) and require human review instead.