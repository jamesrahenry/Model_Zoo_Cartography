# F5P3: scattered-cluster mixture: when does a network forget which cluster it saw?

*Written: 2027-01-02 UTC (commit time gives the order), before any study net is trained. Exploratory stream.*

## Task
`scatter`: 40 Gaussian clusters with orthonormal means (separation 4.0), four assigned to each of 10 classes at random, whitened to mean 0 and covariance I. The label is the class; a net has to recognise the cluster to name it. The cluster id is known for every sample.
Same nets and training as F5P2: 256 x 32, 12 nets per instance, task seeds 101-103, init seeds 70000 + 100*i + 0..11. Inclusion rule as F5P2. A laptop pilot (task seed 0, init seeds 9000+) may check that the task is learnable; the separation is fixed after it and before training.

## Measures
- **Cluster decoding within class**, per layer (0, 1, 2, 4, 6, 8, 12, 16, 20, 24, 28, 31): ridge probe fitted separately in each class to tell its 4 clusters apart; 8192 fit and 4096 test inputs; chance 0.25. Trained and untrained.
- **Twin agreement:** transport correlation under true pairing, within-class permutation and within-cluster permutation, 6 pairs per instance.

## Predictions
- **S1.** Median validation accuracy >= 0.75 in all three instances.
- **S2.** Trained cluster decoding peaks at >= 0.7 and by layer 31 is at least 0.15 below its peak.
- **S3.** At layers 0-8, within-cluster permutation keeps more transport correlation than within-class permutation by >= 0.05 (mean over those layers), in all three instances.
- **S4.** Twins forget together: for each net take the first layer after its peak where decoding has lost half of its total fall (peak to layer 31); within an instance these layers span at most two positions in the layer list above. (Not evaluable where S2 fails.)

## Commitments
Failed predictions first; thresholds frozen; deviations dated.
