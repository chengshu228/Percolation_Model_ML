[简体中文](https://github.com/chengshu228/Percolation_Model_ML/blob/main/README.md)　|　[**English**](https://github.com/chengshu228/Percolation_Model_ML/blob/main/README.en.md)

# Can a neural network recognize a percolation transition?

As more sites on a random square lattice become occupied, a path can emerge from the top to the bottom. These Monte Carlo experiments ask which physical quantities a CNN can recover from a lattice image and whether it can locate the critical region.

[Sample generator](generate_data.py) · [CNN](CNN.py) · [Critical-region classifier](train_cnn_critical_percolation_classifier.py) · [Preprint](https://arxiv.org/abs/2101.08928)

## Three quantities to distinguish

| Symbol | Meaning | Experiment |
| --- | --- | --- |
| `p` | Probability of occupying a site | [Occupation probability](train-cnn-percolation.py) |
| `Π` | Fraction of samples at a given `p` with a top-to-bottom path | [Spanning probability](train-cnn-pi.py) |
| `P` | Mean fraction of sites in the selected spanning cluster | [Cluster fraction](train-cnn-p.py) |

The generator labels connected components on a **28 × 28** grid and checks for a shared nonzero label on the first and last rows. It tests 40 probabilities from 0.41 to 0.80.

## Explore the experiments

- **Criticality and noise** · Compare [threshold classification](train_cnn_critical_percolation_classifier.py), [perturbations](train-cnn-p-noise.py) and [inference](train-cnn-p-inference.py).
- **Low-dimensional representations** · Explore the [VAE](train-vae.py), [conditional VAE](train-cvae.py), [principal components](plot-1st-2nd_principal_component.py) and [K-means](plot-kmeans.py). The preprint reports a significant linear correlation between the first principal component and `p`. It found no significant linear correlation with the other two observables.

## Run a small check

In [generate_data.py](generate_data.py), each sweep draws one random lattice and thresholds it at 40 probabilities. The default 10,000 retained sweeps produce 400,000 flattened lattices of length 784. The 50 warm-up sweeps are excluded.

- For a small check, work in a copy, set `sweeps = 2` and `relax = 0`, and direct output to an empty directory. The HDF5 writer opens files in overwrite mode. Expect `x` to have shape `(80, 784)` and `Pi` and `P` to each have 40 entries under the key `elem`.
- `Pi` counts top-to-bottom connections. When several clusters span the grid, this generator uses the first matching label for `P`. Keep the 40 thresholds from a single random draw together when splitting by sweep.

Check the [training loader](utils.py) against the chosen generator before starting a long run. Some variants expect different filenames and label shapes.

## Data and dependencies

Generation uses NumPy, SciPy and h5py. The networks use TensorFlow/Keras. The default HDF5 files are `x`, `Pi`, `P`, `per` and `percolation`. Some training scripts look for variants such as `x_1000` and `P_1000`. Check [alternative generation](new_generate_data.py), file paths and label dimensions before training.

## Citation

**Cheng, S.**, He, F., Zhang, H., Zhu, K.-D., & Shi, Y. (2021). Machine learning percolation model [Preprint]. arXiv. [DOI 10.48550/arXiv.2101.08928](https://doi.org/10.48550/arXiv.2101.08928) · [Research summary](https://chengshu228.github.io/en/papers/percolation/)
