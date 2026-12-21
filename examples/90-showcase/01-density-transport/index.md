# From Noise to a Logo

**Can you draw the TorchEBM wordmark by sampling points?** Give each point
only its current position and an energy function. The letters are low-energy
regions, so points tend to collect along their strokes.

## What to watch

At first the points fill a square. As the sampler runs, broad clusters form,
then the triangle and individual letters become visible. The script prints
the fraction of points whose nearest pixel has more than half the peak
target weight. On a CPU run with the default logo, that fraction rose from
**4.2% to 90.0%**. This measures how well the points trace the shape. It
does not establish convergence to the target distribution.

## How TorchEBM does it

1. `ImageDensity` subclasses `BaseModel`. It turns brightness into a positive
   weight \(\rho(x)\) and returns \(E(x) = -\log \rho(x)\). Bilinear interpolation
   lets PyTorch differentiate the energy between pixels.
2. `LangevinDynamics` updates all 11,000 points in one batch. Each step combines
   a move toward lower energy with random noise.
3. The script starts with a blurred logo so points far from the letters have a
   direction to follow. Over six stages it sharpens the target and reduces
   the step size and noise. `return_trajectory=True` records the motion.

## Try it

Install `numpy`, `matplotlib` and `pillow` alongside TorchEBM. The default run
draws the wordmark locally and writes `assets/density_transport_logo.gif`
beside the script. Add `--target galaxy` to use the same sampler on a spiral
galaxy. The optional `galaxy`, `neuron` and `starry_night` targets download
images from Wikimedia Commons.
