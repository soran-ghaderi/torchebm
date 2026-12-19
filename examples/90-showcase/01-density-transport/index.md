# Annealed Langevin on an Image

The grayscale image, after a gamma of 2.2, is an unnormalized density
\(\rho(x)\) on the square \([-1, 1]^2\), and the energy is
\(E(x) = -\log \rho(x)\). `ImageDensity` reads it by bilinear interpolation
(`grid_sample`), so autograd gives the score. 11,000 particles start uniform on
the square, and `LangevinDynamics` samples them in six stages: the image is
blurred with a Gaussian of radius 36 px, then 16, 7, 3, 1.2 and 0.5 px, while the
step size and the noise scale decrease.

Needs `numpy`, `matplotlib` and `pillow`. The `galaxy`, `neuron` and
`starry_night` images are downloaded from Wikimedia Commons; `logo` is rendered
locally.

Writes `assets/density_transport_<target>.gif` next to the script.
