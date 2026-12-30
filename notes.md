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
Fashion MNIST          |   0.0892 |    0.8649 |       0.3547

Trends (as we rotate the image through 15-90 degrees): (1) Accuracy decreases greatly; (2) Confidence decreases, with the lowest confidence being 85% when accuracy is ~10%, meaning a >75% overconfidence gap; classic sign of a dangerous model. (3) Mean Entropy (Uncertainty) increases, but only to ~15% of the maximum (ln(10) = 2.30 nats, curr ~0.35 nats) uncertainty a model could theoretically achieve.