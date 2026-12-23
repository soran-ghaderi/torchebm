r"""Dataset Generators Module."""

import math
import warnings

import torch
from torch.utils.data import Dataset
from abc import ABC, abstractmethod
from typing import Literal, Optional, Sequence, Union, Tuple

# --- Base Class ---


class BaseSyntheticDataset(Dataset, ABC):
    """
    Abstract base class for generating 2D synthetic datasets.

    Subclasses draw every random number with ``generator=self.generator``, a
    local `torch.Generator` seeded with ``seed`` (``None`` without a seed), so
    a seed never changes the global random state.

    Args:
        n_samples (int): The total number of samples to generate.
        device (Optional[Union[str, torch.device]]): The device to place the tensor on.
        dtype (torch.dtype): The data type for the output tensor.
        seed (Optional[int]): A random seed for reproducibility.
    """

    def __init__(
        self,
        n_samples: int,
        device: Optional[Union[str, torch.device]] = None,
        dtype: torch.dtype = torch.float32,
        seed: Optional[int] = None,
    ):
        if n_samples <= 0:
            raise ValueError("n_samples must be positive")

        self.n_samples = n_samples
        self.device = device
        self.dtype = dtype
        self.seed = seed
        self.data: Optional[torch.Tensor] = None  # Data will be stored here
        self._generate()  # Generate data upon initialization

    def _make_generator(self):
        """Sets `self.generator`: a `torch.Generator` seeded with `seed`, or `None`."""
        self.generator = None
        if self.seed is not None:
            device = torch.get_default_device() if self.device is None else self.device
            self.generator = torch.Generator(device=device).manual_seed(self.seed)

    def _randn(self, like: torch.Tensor) -> torch.Tensor:
        """Standard normal noise with the shape, device and dtype of `like`."""
        return torch.randn(
            like.shape, generator=self.generator, device=like.device, dtype=like.dtype
        )

    @abstractmethod
    def _generate_data(self) -> torch.Tensor:
        """
        Core data generation logic to be implemented by subclasses.
        """
        pass

    def _generate(self):
        """Internal method to handle seeding and call the generation logic."""
        self._make_generator()
        # Generate data using the subclass implementation
        generated_output = self._generate_data()

        # Ensure it's a tensor and on the correct device/dtype
        if isinstance(generated_output, torch.Tensor):
            self.data = generated_output.to(dtype=self.dtype, device=self.device)
        else:
            try:
                self.data = torch.as_tensor(
                    generated_output, dtype=self.dtype, device=self.device
                )
            except (TypeError, RuntimeError) as exc:
                raise TypeError(
                    f"_generate_data must return a NumPy array or PyTorch Tensor, got {type(generated_output)}"
                ) from exc

        # Verify batch_shape
        if self.data.shape[0] != self.n_samples:
            warnings.warn(
                f"Generated data has {self.data.shape[0]} samples, but {self.n_samples} were requested. Check generation logic.",
                RuntimeWarning,
            )
            # Optional: adjust self.n_samples or raise error depending on desired strictness
            # self.n_samples = self.data.batch_shape[0]

    def regenerate(self, seed: Optional[int] = None):
        """
        Re-generates the dataset, optionally with a new seed.

        Args:
            seed (Optional[int]): A new random seed. If `None`, the original seed is used.
        """
        if seed is not None:
            self.seed = seed  # Update the seed if a new one is provided
        self._generate()

    def get_data(self) -> torch.Tensor:
        """
        Returns the entire generated dataset as a single tensor.
        """
        if self.data is None:
            # Should not happen if _generate() is called in __init__
            self._generate()
        return self.data

    def get_batch(self, batch_size: int, *, replacement: bool = True) -> torch.Tensor:
        r"""Draw a random batch from the stored points, with replacement by default."""
        if batch_size <= 0 or (not replacement and batch_size > len(self)):
            raise ValueError("Invalid batch_size for the requested sampling mode")
        data = self.get_data()
        if replacement:
            indices = torch.randint(
                len(self), (batch_size,), device=data.device, generator=self.generator
            )
        else:
            indices = torch.randperm(
                len(self), device=data.device, generator=self.generator
            )[:batch_size]
        return data.index_select(0, indices)

    def nearest_distances(self, samples: torch.Tensor) -> torch.Tensor:
        r"""Return the Euclidean distance from each sample to its nearest stored point."""
        return torch.cdist(samples, self.get_data()).amin(dim=-1)

    def __len__(self) -> int:
        """Returns the number of samples in the dataset."""
        return self.n_samples

    def __getitem__(self, idx: int) -> torch.Tensor:
        """
        Returns the sample at the specified index.
        """
        if self.data is None:
            self._generate()  # Ensure data exists

        if not 0 <= idx < self.n_samples:
            raise IndexError(
                f"Index {idx} out of bounds for dataset with size {self.n_samples}"
            )
        return self.data[idx]

    def __repr__(self) -> str:
        """String representation of the dataset object."""
        params = [f"n_samples={self.n_samples}"]
        # Add specific params from subclasses if desired, e.g. by inspecting self.__dict__
        # Or define __repr__ in subclasses
        return f"{self.__class__.__name__}({', '.join(params)}, device={self.device}, dtype={self.dtype})"


# --- Concrete Dataset Classes ---


class GaussianMixtureDataset(BaseSyntheticDataset):
    r"""Isotropic Gaussian components at specified centers or on a circle.

    By default the stored dataset has balanced component counts. Passing
    `weights` draws independent component labels instead. `labels` contains
    the component indices of the stored points in `get_data()` order.

    Args:
        n_samples: Number of stored points.
        n_components: Number of modes. Defaults to eight or the number of centers.
        std: Standard deviation per coordinate. Zero gives a discrete mixture.
        radius: Radius of the circle when centers are omitted.
        device: Device for the points and labels.
        dtype: Floating point dtype of the points.
        seed: Optional local random seed.
        centers: Custom component locations of shape `(n_components, 2)`.
        weights: Nonnegative relative probabilities, one per component.
    """

    def __init__(
        self,
        n_samples: int = 2000,
        n_components: Optional[int] = None,
        std: float = 0.05,
        radius: float = 1.0,
        device: Optional[Union[str, torch.device]] = None,
        dtype: torch.dtype = torch.float32,
        seed: Optional[int] = None,
        *,
        centers: Optional[torch.Tensor] = None,
        weights: Optional[Sequence[float]] = None,
    ):
        if not math.isfinite(std) or std < 0:
            raise ValueError("std must be non-negative and finite")
        if centers is None:
            n_components = 8 if n_components is None else n_components
            centers = self.ring_centers(n_components, radius, device=device, dtype=dtype)
        else:
            centers = torch.as_tensor(centers, device=device, dtype=dtype)
            if centers.ndim != 2 or centers.size(1) != 2 or not len(centers):
                raise ValueError("centers must have shape (n_components, 2)")
            if n_components is not None and n_components != len(centers):
                raise ValueError("n_components must match the number of centers")
        self.centers = centers
        self.n_components = len(centers)
        self.std = std
        self.radius = radius
        self.weights = None
        if weights is not None:
            probs = torch.as_tensor(weights, device=centers.device, dtype=torch.float64)
            if probs.shape != (self.n_components,):
                raise ValueError("weights must have one entry per component")
            total = probs.sum()
            if not (torch.isfinite(total) & (total > 0) & (probs >= 0).all()):
                raise ValueError("weights must be finite, nonnegative and have a positive sum")
            self.weights = (probs / total).to(dtype=dtype)
        super().__init__(
            n_samples=n_samples, device=centers.device, dtype=dtype, seed=seed
        )

    @staticmethod
    def ring_centers(
        n_components: int,
        radius: float = 1.0,
        *,
        device: Optional[Union[str, torch.device]] = None,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        r"""Return equally spaced centers starting at `(radius, 0)`."""
        if n_components <= 0:
            raise ValueError("n_components must be positive")
        angles = torch.linspace(
            0, 2 * math.pi, n_components + 1, device=device, dtype=dtype
        )[:-1]
        return radius * torch.stack((angles.cos(), angles.sin()), dim=1)

    def _points(self, labels: torch.Tensor) -> torch.Tensor:
        points = self.centers.index_select(0, labels)
        if self.std:
            points.add_(self._randn(points), alpha=self.std)
        return points

    def sample(
        self, n_samples: int, *, return_labels: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        r"""Draw fresh independent samples, optionally paired with component labels."""
        if n_samples <= 0:
            raise ValueError("n_samples must be positive")
        if self.weights is None:
            labels = torch.randint(
                self.n_components, (n_samples,),
                device=self.device, generator=self.generator,
            )
        else:
            labels = torch.multinomial(
                self.weights, n_samples, replacement=True, generator=self.generator
            )
        points = self._points(labels)
        return (points, labels) if return_labels else points

    def _generate_data(self) -> torch.Tensor:
        if self.weights is not None:
            points, self.labels = self.sample(self.n_samples, return_labels=True)
            return points
        indices = torch.randperm(
            self.n_samples, generator=self.generator, device=self.device
        )
        self.labels = indices.remainder(self.n_components)
        return self._points(self.labels)

    def mode_statistics(self, samples: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        r"""Return the fraction assigned to each nearest center and the RMS distance."""
        dtype = torch.promote_types(samples.dtype, torch.float32)
        distance, nearest = torch.cdist(
            samples.to(dtype), self.centers.to(dtype)
        ).min(dim=1)
        counts = distance.new_zeros(self.n_components)
        counts.scatter_add_(0, nearest, torch.ones_like(distance))
        return counts / len(samples), distance.square().mean().sqrt()


class EightGaussiansDataset(BaseSyntheticDataset):
    """
    Generates samples from the '8 Gaussians' mixture distribution.

    Args:
        n_samples (int): The total number of samples.
        std (float): The standard deviation of each component.
        scale (float): A scaling factor for the centers of the Gaussians.
        device (Optional[Union[str, torch.device]]): The device for the tensor.
        dtype (torch.dtype): The data type for the tensor.
        seed (Optional[int]): A random seed for reproducibility.
    """

    def __init__(
        self,
        n_samples: int = 2000,
        std: float = 0.02,
        scale: float = 2.0,
        device: Optional[Union[str, torch.device]] = None,
        dtype: torch.dtype = torch.float32,
        seed: Optional[int] = None,
    ):
        if not math.isfinite(std) or std < 0:
            raise ValueError("std must be non-negative and finite")
        self.std = std
        self.scale = scale
        # Define the specific 8 centers
        diag = 1.0 / math.sqrt(2)
        self.centers_torch = (
            torch.tensor(
                [
                    (1, 0),
                    (-1, 0),
                    (0, 1),
                    (0, -1),
                    (diag, diag),
                    (diag, -diag),
                    (-diag, diag),
                    (-diag, -diag),
                ],
                device=device,
                dtype=dtype,
            )
            * self.scale
        )
        self.n_components = 8
        super().__init__(n_samples=n_samples, device=device, dtype=dtype, seed=seed)

    def _generate_data(self) -> torch.Tensor:
        data = torch.empty(self.n_samples, 2, device=self.device, dtype=self.dtype)
        samples_per_component = self.n_samples // self.n_components
        remainder = self.n_samples % self.n_components

        current_idx = 0
        for i in range(self.n_components):
            num = samples_per_component + (1 if i < remainder else 0)
            if num == 0:
                continue
            end_idx = current_idx + num
            noise = (
                torch.randn(
                    num, 2, generator=self.generator, device=self.device, dtype=self.dtype
                )
                * self.std
            )
            data[current_idx:end_idx] = self.centers_torch[i] + noise
            current_idx = end_idx

        data = data[
            torch.randperm(self.n_samples, generator=self.generator, device=self.device)
        ]
        return data


class TwoMoonsDataset(BaseSyntheticDataset):
    """
    Generates the 'two moons' dataset.

    Args:
        n_samples (int): The total number of samples.
        noise (float): The standard deviation of the Gaussian noise to add.
        device (Optional[Union[str, torch.device]]): The device for the tensor.
        dtype (torch.dtype): The data type for the tensor.
        seed (Optional[int]): A random seed for reproducibility.
    """

    def __init__(
        self,
        n_samples: int = 2000,
        noise: float = 0.05,
        device: Optional[Union[str, torch.device]] = None,
        dtype: torch.dtype = torch.float32,
        seed: Optional[int] = None,
    ):
        self.noise = noise
        super().__init__(n_samples=n_samples, device=device, dtype=dtype, seed=seed)

    def _generate_data(self) -> torch.Tensor:
        n_samples_out = self.n_samples // 2
        n_samples_in = self.n_samples - n_samples_out

        outer = torch.linspace(
            0, math.pi, n_samples_out, device=self.device, dtype=self.dtype
        )
        inner = torch.linspace(
            0, math.pi, n_samples_in, device=self.device, dtype=self.dtype
        )

        data = torch.stack(
            (
                torch.cat((torch.cos(outer), 1 - torch.cos(inner))),
                torch.cat((torch.sin(outer), 1 - torch.sin(inner) - 0.5)),
            ),
            dim=1,
        )
        data += self._randn(data) * self.noise

        return data


class SwissRollDataset(BaseSyntheticDataset):
    r"""A 2D spiral with Gaussian noise added before normalization.

    Each draw is centered and scaled so its mean coordinate standard
    deviation is 0.5. A single point or constant draw centers to zero.

    Args:
        n_samples (int): The number of samples.
        noise (float): The standard deviation of the Gaussian noise to add.
        arclength (float): A factor controlling how many rolls the spiral has.
        device (Optional[Union[str, torch.device]]): The device for the tensor.
        dtype (torch.dtype): The data type for the tensor.
        seed (Optional[int]): A random seed for reproducibility.
    """

    def __init__(
        self,
        n_samples: int = 2000,
        noise: float = 0.05,
        arclength: float = 3.0,
        device: Optional[Union[str, torch.device]] = None,
        dtype: torch.dtype = torch.float32,
        seed: Optional[int] = None,
    ):
        self.noise = noise
        self.arclength = arclength
        super().__init__(n_samples=n_samples, device=device, dtype=dtype, seed=seed)

    def _generate_data(self) -> torch.Tensor:
        # Logic from make_swiss_roll
        u = torch.rand(
            self.n_samples, generator=self.generator, device=self.device, dtype=self.dtype
        )
        t = self.arclength * math.pi * (1 + 2 * u)
        data = torch.stack((t * torch.cos(t), t * torch.sin(t)), dim=1)
        data += self._randn(data) * self.noise

        scale = 2 * data.std(dim=0, correction=int(self.n_samples > 1)).mean()
        return (data - data.mean(dim=0)) / scale.clamp_min(torch.finfo(self.dtype).tiny)


class CircleDataset(BaseSyntheticDataset):
    """
    Generates points sampled uniformly on a circle with noise.

    Args:
        n_samples (int): The number of samples.
        noise (float): The standard deviation of the Gaussian noise to add.
        radius (float): The radius of the circle.
        device (Optional[Union[str, torch.device]]): The device for the tensor.
        dtype (torch.dtype): The data type for the tensor.
        seed (Optional[int]): A random seed for reproducibility.
    """

    def __init__(
        self,
        n_samples: int = 2000,
        noise: float = 0.05,
        radius: float = 1.0,
        device: Optional[Union[str, torch.device]] = None,
        dtype: torch.dtype = torch.float32,
        seed: Optional[int] = None,
    ):
        self.noise = noise
        self.radius = radius
        super().__init__(n_samples=n_samples, device=device, dtype=dtype, seed=seed)

    def _generate_data(self) -> torch.Tensor:
        # Logic from make_circle
        u = torch.rand(
            self.n_samples, generator=self.generator, device=self.device, dtype=self.dtype
        )
        angles = 2 * math.pi * u
        data = torch.stack(
            (self.radius * torch.cos(angles), self.radius * torch.sin(angles)), dim=1
        )
        data += self._randn(data) * self.noise

        return data


class CheckerboardDataset(BaseSyntheticDataset):
    r"""Uniform points on alternating cells of a square checkerboard.

    Args:
        n_samples: Number of stored points.
        range_limit: Half-width of the square centered at the origin.
        noise: Standard deviation of Gaussian noise added after sampling.
        device: Device for the points.
        dtype: Floating point dtype of the points.
        seed: Optional local random seed.
        cell_size: Side length of a cell. The origin is a cell corner.
        parity: Occupied cells have an odd or even sum of grid indices,
            computed by flooring each coordinate divided by `cell_size`.
    """

    def __init__(
        self,
        n_samples: int = 2000,
        range_limit: float = 4.0,
        noise: float = 0.0,
        device: Optional[Union[str, torch.device]] = None,
        dtype: torch.dtype = torch.float32,
        seed: Optional[int] = None,
        *,
        cell_size: float = 1.0,
        parity: Literal["odd", "even"] = "odd",
    ):
        if not math.isfinite(range_limit) or range_limit <= 0:
            raise ValueError("range_limit must be positive and finite")
        if not math.isfinite(cell_size) or cell_size <= 0:
            raise ValueError("cell_size must be positive and finite")
        if parity not in ("odd", "even"):
            raise ValueError("parity must be 'odd' or 'even'")
        if not math.isfinite(noise) or noise < 0:
            raise ValueError("noise must be non-negative and finite")
        self.range_limit = range_limit
        self.noise = noise
        self.cell_size = cell_size
        self.parity = parity
        super().__init__(n_samples=n_samples, device=device, dtype=dtype, seed=seed)

    def sample(self, n_samples: int) -> torch.Tensor:
        r"""Draw fresh points without changing the stored dataset.

        Reflecting the other color across the horizontal axis preserves
        area even for partially covered cells. On a grid line the reflection
        keeps the same color, so move into the adjacent cell. For partial
        cells keep both signs strictly inside the upper bound.
        """
        if n_samples <= 0:
            raise ValueError("n_samples must be positive")
        points = torch.rand(
            n_samples, 2, generator=self.generator, device=self.device, dtype=self.dtype
        ).mul_(2).sub_(1).mul_(self.range_limit)
        if self.range_limit % self.cell_size:
            limit = points.new_full((), self.range_limit)
            interior = torch.nextafter(limit, -limit)
            points.clamp_(-interior, interior)
        scaled = points / self.cell_size
        cells = scaled.floor()
        parity = cells.sum(dim=1).remainder_(2)
        y = points[:, 1]
        reflected = torch.where(
            scaled[:, 1] == cells[:, 1],
            (-y - self.cell_size / 2).clamp_min(-self.range_limit),
            -y,
        )
        y.copy_(torch.where(parity == int(self.parity == "odd"), y, reflected))
        if self.noise:
            points.add_(self._randn(points), alpha=self.noise)
        return points

    def _generate_data(self) -> torch.Tensor:
        return self.sample(self.n_samples)

    def cell_fractions(self, samples: torch.Tensor) -> torch.Tensor:
        r"""Fraction of all samples in each occupied cell, ordered by row.

        Their sum is the share inside the checkerboard pattern. Noise may
        put samples outside its bounds or in a cell of the opposite color.
        """
        half = math.ceil(self.range_limit / self.cell_size)
        cells = (samples / self.cell_size).floor().long()
        inside = (samples >= -self.range_limit) & (samples < self.range_limit)
        occupied = cells.sum(dim=1).remainder(2) == int(self.parity == "odd")
        valid = inside.all(dim=1) & occupied
        index = (cells[:, 1] + half) * half + (cells[:, 0] + half) // 2
        dtype = torch.promote_types(samples.dtype, torch.float32)
        counts = samples.new_zeros(2 * half**2, dtype=dtype)
        counts.scatter_add_(0, index.masked_fill(~valid, 0), valid.to(dtype))
        return counts / len(samples)


class PinwheelDataset(BaseSyntheticDataset):
    """
    Generates the pinwheel dataset with curved blades.

    Args:
        n_samples (int): The total number of samples.
        n_classes (int): The number of 'blades' in the pinwheel.
        noise (float): The standard deviation of the final additive Cartesian noise.
        radial_scale (float): Controls the maximum radius/length of the blades.
        angular_scale (float): Controls the standard deviation of the angle noise (thickness).
        spiral_scale (float): Twist in radians from the center to the tip of each arm.
        device (Optional[Union[str, torch.device]]): The device for the tensor.
        dtype (torch.dtype): The data type for the tensor.
        seed (Optional[int]): A random seed for reproducibility.
    """

    def __init__(
        self,
        n_samples: int = 2000,
        n_classes: int = 5,
        noise: float = 0.05,
        radial_scale: float = 2.0,
        angular_scale: float = 0.1,
        spiral_scale: float = 1.2,
        device: Optional[Union[str, torch.device]] = None,
        dtype: torch.dtype = torch.float32,
        seed: Optional[int] = None,
    ):
        if n_classes <= 0:
            raise ValueError("n_classes must be positive")
        self.n_classes = n_classes
        self.noise = noise
        self.radial_scale = radial_scale
        self.angular_scale = angular_scale
        self.spiral_scale = spiral_scale
        super().__init__(n_samples=n_samples, device=device, dtype=dtype, seed=seed)

    def _generate_data(self) -> torch.Tensor:
        # Logic from make_pinwheel
        all_points = []
        samples_per_class = self.n_samples // self.n_classes
        remainder = self.n_samples % self.n_classes

        for class_idx in range(self.n_classes):
            n_class_samples = samples_per_class + (1 if class_idx < remainder else 0)
            if n_class_samples == 0:
                continue

            t = torch.sqrt(
                torch.rand(
                    n_class_samples,
                    generator=self.generator,
                    device=self.device,
                    dtype=self.dtype,
                )
            )
            radii = t * self.radial_scale
            base_angle = class_idx * (2 * math.pi / self.n_classes)
            spiral_angle = self.spiral_scale * t
            angle_noise = (
                torch.randn(
                    n_class_samples,
                    generator=self.generator,
                    device=self.device,
                    dtype=self.dtype,
                )
                * self.angular_scale
            )
            thetas = base_angle + spiral_angle + angle_noise

            all_points.append(
                torch.stack(
                    (radii * torch.cos(thetas), radii * torch.sin(thetas)), dim=1
                )
            )

        data = torch.cat(all_points, dim=0)
        data = data[
            torch.randperm(data.shape[0], generator=self.generator, device=self.device)
        ]

        if self.noise > 0:
            data += self._randn(data) * self.noise

        return data


# class GridDataset(BaseSyntheticDataset):
#     """
#     Generates points on a 2D grid.
#
#     Note: The total number of samples will be `n_samples_per_dim` ** 2.
#
#     Args:
#         n_samples_per_dim (int): The number of points along each dimension.
#         range_limit (float): Defines the square region `[-lim, lim] x [-lim, lim]`.
#         noise (float): The standard deviation of the Gaussian noise to add.
#         device (Optional[Union[str, torch.device]]): The device for the tensor.
#         dtype (torch.dtype): The data type for the tensor.
#         seed (Optional[int]): A random seed for reproducibility (primarily affects noise).
#     """
#
#     def __init__(
#         self,
#         n_samples_per_dim: int = 10,
#         range_limit: float = 1.0,
#         noise: float = 0.01,
#         device: Optional[Union[str, torch.device]] = None,
#         dtype: torch.dtype = torch.float32,
#         seed: Optional[int] = None,  # Seed mainly affects noise here
#     ):
#         if n_samples_per_dim <= 0:
#             raise ValueError("n_samples_per_dim must be positive")
#         self.n_samples_per_dim = n_samples_per_dim
#         self.range_limit = range_limit
#         self.noise = noise
#         # Override n_samples for the base class
#         total_samples = n_samples_per_dim * n_samples_per_dim
#         super().__init__(n_samples=total_samples, device=device, dtype=dtype, seed=seed)
#
#     def _generate_data(self) -> torch.Tensor:
#         # Logic from make_2d_grid
#         x_coords = np.linspace(
#             -self.range_limit, self.range_limit, self.n_samples_per_dim
#         )
#         y_coords = np.linspace(
#             -self.range_limit, self.range_limit, self.n_samples_per_dim
#         )
#         xv, yv = np.meshgrid(x_coords, y_coords)
#         X = np.vstack([xv.flatten(), yv.flatten()]).T.astype(np.float32)
#
#         tensor_data = torch.from_numpy(X)
#         # Apply noise using torch random functions (affected by seed set in base class)
#         tensor_data += torch.randn_like(tensor_data) * self.noise
#
#         return tensor_data


class GridDataset(BaseSyntheticDataset):
    """
    Generates points on a 2D grid.

    Note: The total number of samples will be `n_samples_per_dim` ** 2.

    Args:
        n_samples_per_dim (int): The number of points along each dimension.
        range_limit (float): Defines the square region `[-lim, lim] x [-lim, lim]`.
        noise (float): The standard deviation of the Gaussian noise to add.
        device (Optional[Union[str, torch.device]]): The device for the tensor.
        dtype (torch.dtype): The data type for the tensor.
        seed (Optional[int]): A random seed for reproducibility (primarily affects noise).
        bounds: Optional `((xmin, xmax), (ymin, ymax))` replacing `range_limit`.
    """

    def __init__(
        self,
        n_samples_per_dim: int = 10,
        range_limit: float = 1.0,
        noise: float = 0.01,
        device: Optional[Union[str, torch.device]] = None,
        dtype: torch.dtype = torch.float32,
        seed: Optional[int] = None,
        *,
        bounds: Optional[Tuple[Tuple[float, float], Tuple[float, float]]] = None,
    ):
        if n_samples_per_dim <= 0:
            raise ValueError("n_samples_per_dim must be positive")
        self.bounds = bounds
        self.n_samples_per_dim = n_samples_per_dim
        self.range_limit = range_limit
        self.noise = noise
        # Override n_samples for the base class
        total_samples = n_samples_per_dim * n_samples_per_dim
        super().__init__(n_samples=total_samples, device=device, dtype=dtype, seed=seed)

    def _generate_data(self) -> torch.Tensor:
        bounds = self.bounds
        if bounds is None:
            bounds = ((-self.range_limit, self.range_limit),) * 2
        x, y = (
            torch.linspace(
                lower, upper, self.n_samples_per_dim, device=self.device, dtype=self.dtype
            )
            for lower, upper in bounds
        )
        points = torch.cartesian_prod(x, y)
        if self.noise > 0:
            points.add_(self._randn(points), alpha=self.noise)
        return points

    def meshgrid(self) -> Tuple[torch.Tensor, torch.Tensor]:
        r"""Return x and y coordinate matrices aligned with the stored points."""
        n = self.n_samples_per_dim
        return self.get_data().view(n, n, 2).unbind(dim=-1)


# r"""
# Dataset Generators Module.
#
# This module provides a collection of functions for generating synthetic datasets commonly used
# in testing and evaluating energy-based models. These generators create various 2D distributions
# with different characteristics, making them ideal for visualization and demonstration purposes.
#
# !!! success "Key Features"
#     - Diverse collection of 2D synthetic distributions.
#     - Configurable sample sizes, noise levels, and distribution parameters.
#     - Device and dtype support for tensor outputs.
#     - Visualization support for generated datasets.
#
# ---
#
# ## Module Components
#
# Functions:
#     make_gaussian_mixture: Generates samples from a 2D Gaussian mixture arranged in a circle.
#     make_8gaussians: Generates samples from a specific 8-component Gaussian mixture.
#     make_two_moons: Generates the classic "two moons" dataset.
#     make_swiss_roll: Generates a 2D Swiss roll dataset.
#     make_circle: Generates points sampled uniformly on a circle with noise.
#     make_checkerboard: Generates points in a 2D checkerboard pattern.
#     make_pinwheel: Generates the pinwheel dataset with specified number of "blades".
#     make_2d_grid: Generates points on a regular 2D grid with optional noise.
#
# ---
#
# ## Usage Example
#
# !!! example "Generating and Visualizing Datasets"
#     ```python
#     from torchebm.datasets.generators import make_two_moons, make_gaussian_mixture
#     import matplotlib.pyplot as plt
#     import torch
#
#     # Generate 1000 samples from the Two Moons distribution
#     moons_data = make_two_moons(n_samples=1000, noise=0.05)
#
#     # Generate 500 samples from a 4-component Gaussian mixture
#     mixture_data = make_gaussian_mixture(n_samples=500, n_components=4, std=0.1)
#
#     # Visualize the datasets
#     plt.figure(figsize=(10, 5))
#     plt.subplot(1, 2, 1)
#     plt.scatter(moons_data[:, 0], moons_data[:, 1], s=5)
#     plt.title("Two Moons")
#     plt.subplot(1, 2, 2)
#     plt.scatter(mixture_data[:, 0], mixture_data[:, 1], s=5)
#     plt.title("Gaussian Mixture")
#     plt.show()
#     ```
#
# ---
#
# ## Mathematical Background
#
# !!! info "Distribution Characteristics"
#     Each dataset generator creates points from a different probability distribution:
#
#     - **Gaussian Mixtures**: Weighted combinations of Gaussian distributions, often arranged
#       in specific patterns like circles.
#     - **Two Moons**: Two interlocking half-circles with added noise, creating a challenging
#       bimodal distribution that's not linearly separable.
#     - **Checkerboard**: Alternating high and low density regions in a grid pattern, testing
#       an EBM's ability to capture multiple modes in a regular structure.
#     - **Swiss Roll**: A 2D manifold with spiral structure, testing the model's ability to
#       learn curved manifolds.
#
# !!! tip "Choosing a Dataset"
#     - For testing basic density estimation: use `make_gaussian_mixture`
#     - For evaluating mode-seeking behavior: use `make_8gaussians` or `make_checkerboard`
#     - For testing separation of entangled distributions: use `make_two_moons`
#     - For manifold learning: use `make_swiss_roll` or `make_circle`
#
# ---
#
# ## Implementation Details
#
# !!! note "Device Handling"
#     All generators create tensors that can be placed directly on a specified device,
#     making them integration-friendly with CUDA-based models.
#
# !!! warning "Random Number Generation"
#     The generators use PyTorch and NumPy random functions. For reproducible results,
#     set random seeds before calling these functions:
#     ```python
#     import torch
#     import numpy as np
#
#     torch.manual_seed(42)
#     np.random.seed(42)
#     ```
# """
#
# import torch
# import numpy as np
# from typing import Optional, Union, Tuple
#
#
# def _to_tensor(
#     data: np.ndarray,
#     dtype: torch.dtype = torch.float32,
#     device: Optional[Union[str, torch.device]] = None,
# ) -> torch.Tensor:
#     """
#     Convert NumPy array to PyTorch tensor with specified dtype and device.
#
#     Args:
#         data: NumPy array to convert.
#         dtype: PyTorch data type for the output tensor.
#         device: Device to place the tensor on.
#
#     Returns:
#         PyTorch tensor with the specified properties.
#     """
#     tensor = torch.from_numpy(data).to(dtype)
#     if device:
#         tensor = tensor.to(torch.device(device))
#     return tensor
#
#
# def make_gaussian_mixture(
#     n_samples: int = 2000,
#     n_components: int = 8,
#     std: float = 0.05,
#     radius: float = 1.0,
#     device: Optional[Union[str, torch.device]] = None,
# ) -> torch.Tensor:
#     """
#     Generates samples from a 2D Gaussian mixture arranged uniformly in a circle.
#
#     Creates a mixture of Gaussian distributions with centers equally spaced on a circle.
#     This distribution is useful for testing mode-seeking behavior in energy-based models.
#
#     Args:
#         n_samples: Total number of samples to generate.
#         n_components: Number of Gaussian components (modes).
#         std: Standard deviation of each Gaussian component.
#         radius: Radius of the circle on which the centers lie.
#         device: Device to place the tensor on.
#
#     Returns:
#         torch.Tensor: Tensor of batch_shape (n_samples, 2) containing the generated points.
#
#     Example:
#         >>> points = make_gaussian_mixture(n_samples=1000, n_components=6, std=0.1)
#         >>> print(points.batch_shape)
#         torch.Size([1000, 2])
#     """
#     if n_components <= 0:
#         raise ValueError("n_components must be positive")
#
#     thetas = np.linspace(0, 2 * np.pi, n_components, endpoint=False)
#     centers = np.array(
#         [(radius * np.cos(t), radius * np.sin(t)) for t in thetas], dtype=np.float32
#     )
#     centers_torch = torch.from_numpy(centers)  # Keep centers on CPU for indexing
#
#     data = torch.empty(n_samples, 2)  # Pre-allocate tensor
#     samples_per_component = n_samples // n_components
#     remainder = n_samples % n_components
#
#     start_idx = 0
#     for i in range(n_components):
#         num = samples_per_component + (1 if i < remainder else 0)
#         if num == 0:
#             continue
#         end_idx = start_idx + num
#         # Sample noise directly on the target device if possible
#         noise = torch.randn(num, 2, device=device) * std
#         data[start_idx:end_idx] = (
#             centers_torch[i].to(device) + noise
#         )  # Move center to device here
#         start_idx = end_idx
#
#     # Shuffle the data to mix components
#     data = data[torch.randperm(n_samples)]
#
#     return data
#
#
# def make_8gaussians(
#     n_samples: int = 2000,
#     std: float = 0.02,
#     scale: float = 2.0,
#     device: Optional[Union[str, torch.device]] = None,
# ) -> torch.Tensor:
#     """
#     Generates samples from the specific '8 Gaussians' mixture.
#
#     This creates a specific arrangement of 8 Gaussian modes commonly used in the
#     energy-based modeling literature, with centers at the compass points and diagonals.
#
#     Args:
#         n_samples: Total number of samples to generate.
#         std: Standard deviation of each Gaussian component.
#         scale: Scaling factor for the centers (often 2).
#         device: Device to place the tensor on.
#
#     Returns:
#         torch.Tensor: Tensor of batch_shape (n_samples, 2) containing the generated points.
#
#     Example:
#         >>> points = make_8gaussians(n_samples=1000, std=0.05)
#         >>> print(points.batch_shape)
#         torch.Size([1000, 2])
#     """
#     centers = (
#         np.array(
#             [
#                 (1, 0),
#                 (-1, 0),
#                 (0, 1),
#                 (0, -1),
#                 (1.0 / np.sqrt(2), 1.0 / np.sqrt(2)),
#                 (1.0 / np.sqrt(2), -1.0 / np.sqrt(2)),
#                 (-1.0 / np.sqrt(2), 1.0 / np.sqrt(2)),
#                 (-1.0 / np.sqrt(2), -1.0 / np.sqrt(2)),
#             ],
#             dtype=np.float32,
#         )
#         * scale
#     )
#
#     return make_gaussian_mixture(
#         n_samples=n_samples,
#         n_components=8,  # Fixed at 8
#         std=std,
#         radius=scale,  # Use scale directly (approximation, centers are fixed)
#         device=device,
#     )
#
#
# def make_two_moons(
#     n_samples: int = 2000,
#     noise: float = 0.05,
#     device: Optional[Union[str, torch.device]] = None,
# ) -> torch.Tensor:
#     """
#     Generates the 'two moons' dataset.
#
#     Creates two interleaving half-circles with added Gaussian noise.
#     This is a classic dataset for testing classification, clustering,
#     and density estimation algorithms.
#
#     Args:
#         n_samples: Total number of samples.
#         noise: Standard deviation of Gaussian noise added.
#         device: Device to place the tensor on.
#
#     Returns:
#         torch.Tensor: Tensor of batch_shape (n_samples, 2) containing the generated points.
#
#     Example:
#         >>> points = make_two_moons(n_samples=1000, noise=0.1)
#         >>> print(points.batch_shape)
#         torch.Size([1000, 2])
#     """
#     n_samples_out = n_samples // 2
#     n_samples_in = n_samples - n_samples_out
#
#     # Outer moon
#     outer_circ_x = np.cos(np.linspace(0, np.pi, n_samples_out))
#     outer_circ_y = np.sin(np.linspace(0, np.pi, n_samples_out))
#     # Inner moon
#     inner_circ_x = 1 - np.cos(np.linspace(0, np.pi, n_samples_in))
#     inner_circ_y = 1 - np.sin(np.linspace(0, np.pi, n_samples_in)) - 0.5
#
#     X = np.vstack(
#         [np.append(outer_circ_x, inner_circ_x), np.append(outer_circ_y, inner_circ_y)]
#     ).T.astype(np.float32)
#
#     # Add noise using torch for potential device efficiency
#     tensor_data = _to_tensor(X, device=device)
#     tensor_data += torch.randn_like(tensor_data) * noise
#
#     return tensor_data
#
#
# def make_swiss_roll(
#     n_samples: int = 2000,
#     noise: float = 0.05,
#     arclength: float = 3.0,  # Controls how many rolls (pi*arclength)
#     device: Optional[Union[str, torch.device]] = None,
# ) -> torch.Tensor:
#     """
#     Generates a 2D Swiss roll dataset.
#
#     The Swiss roll is a classic example of a nonlinear manifold embedded in a higher-dimensional
#     space. This generator creates a 2D version with a spiral structure.
#
#     Args:
#         n_samples: Number of samples.
#         noise: Standard deviation of Gaussian noise added.
#         arclength: Controls the length/tightness of the roll.
#         device: Device to place the tensor on.
#
#     Returns:
#         torch.Tensor: Tensor of batch_shape (n_samples, 2) containing the generated points.
#
#     Example:
#         >>> points = make_swiss_roll(n_samples=1000, noise=0.05, arclength=4.0)
#         >>> print(points.batch_shape)
#         torch.Size([1000, 2])
#     """
#     t = arclength * np.pi * (1 + 2 * np.random.rand(n_samples))
#
#     x = t * np.cos(t)
#     y = t * np.sin(t)
#
#     X = np.vstack((x, y)).T.astype(np.float32)
#
#     # Add noise using torch
#     tensor_data = _to_tensor(X, device=device)
#     tensor_data += torch.randn_like(tensor_data) * noise
#
#     # Center and scale slightly
#     tensor_data = (tensor_data - tensor_data.mean(dim=0)) / (
#         tensor_data.std(dim=0).mean() * 2.0
#     )
#
#     return tensor_data
#
#
# def make_circle(
#     n_samples: int = 2000,
#     noise: float = 0.05,
#     radius: float = 1.0,
#     device: Optional[Union[str, torch.device]] = None,
# ) -> torch.Tensor:
#     """
#     Generates points sampled uniformly on a circle with noise.
#
#     Creates a set of points uniformly distributed around a circle
#     of specified radius, with optional Gaussian noise added.
#
#     Args:
#         n_samples: Number of samples.
#         noise: Standard deviation of Gaussian noise added.
#         radius: Radius of the circle.
#         device: Device to place the tensor on.
#
#     Returns:
#         torch.Tensor: Tensor of batch_shape (n_samples, 2) containing the generated points.
#
#     Example:
#         >>> points = make_circle(n_samples=1000, noise=0.02, radius=1.5)
#         >>> print(points.batch_shape)
#         torch.Size([1000, 2])
#     """
#     angles = 2 * np.pi * np.random.rand(n_samples)
#     x = radius * np.cos(angles)
#     y = radius * np.sin(angles)
#     X = np.vstack((x, y)).T.astype(np.float32)
#
#     # Add noise using torch
#     tensor_data = _to_tensor(X, device=device)
#     tensor_data += torch.randn_like(tensor_data) * noise
#
#     return tensor_data
#
#
# def make_checkerboard(
#     n_samples: int = 2000,
#     range_limit: float = 4.0,
#     noise: float = 0.01,  # Small noise to avoid perfect grid
#     device: Optional[Union[str, torch.device]] = None,
# ) -> torch.Tensor:
#     """
#     Generates points in a 2D checkerboard pattern.
#
#     Creates a dataset with points distributed in a checkerboard pattern
#     of alternating high and low density regions, similar to a 2D chess board.
#
#     Args:
#         n_samples: Target number of samples.
#         range_limit: Defines the square region [-lim, lim] x [-lim, lim].
#         noise: Small Gaussian noise added to points.
#         device: Device to place the tensor on.
#
#     Returns:
#         torch.Tensor: Tensor of batch_shape (n_samples, 2) containing the generated points.
#
#     Example:
#         >>> points = make_checkerboard(n_samples=1000, range_limit=3.0)
#         >>> print(points.batch_shape)
#         torch.Size([1000, 2])
#     """
#     collected_samples = []
#     target = n_samples
#     batch_size = max(1000, n_samples // 10)  # Generate in batches for efficiency
#
#     while len(collected_samples) < target:
#         # Generate points uniformly in the range
#         x = np.random.uniform(-range_limit, range_limit, size=batch_size)
#         y = np.random.uniform(-range_limit, range_limit, size=batch_size)
#
#         # Checkerboard condition: floor(x) + floor(y) is odd
#         # Using ceil or floor changes the exact pattern but maintains the checkerboard
#         keep = (np.floor(x) + np.floor(y)) % 2 != 0
#         valid_points = np.vstack((x[keep], y[keep])).T.astype(np.float32)
#
#         needed = target - len(collected_samples)
#         collected_samples.extend(valid_points[:needed])
#
#     X = np.array(collected_samples, dtype=np.float32)
#     tensor_data = _to_tensor(X, device=device)
#     tensor_data += torch.randn_like(tensor_data) * noise  # Add slight noise
#
#     return tensor_data
#
#
# def make_pinwheel(
#     n_samples: int = 2000,
#     n_classes: int = 5,
#     noise: float = 0.05,  # Final additive Cartesian noise std dev
#     radial_scale: float = 2.0,  # Controls max radius/length of blades
#     angular_scale: float = 0.1,  # Controls std dev of angle noise (blade thickness)
#     spiral_scale: float = 5.0,  # Controls how tightly blades spiral (rate of angle change with radius)
#     seed: Optional[int] = None,  # For reproducibility
#     device: Optional[Union[str, torch.device]] = None,
# ) -> torch.Tensor:
#     """
#     Generates the pinwheel dataset with curved blades, resembling the target image.
#
#     Points are generated in polar coordinates (radius, angle) and then converted
#     to Cartesian coordinates. The angle depends on both the class (blade) and
#     the radius, creating the spiral effect. Density decreases radially due to
#     the sqrt(uniform) distribution used for the base radial variable.
#
#     Args:
#         n_samples: Total number of samples.
#         n_classes: Number of 'blades' in the pinwheel.
#         noise: Standard deviation of Gaussian noise added to final Cartesian coordinates.
#         radial_scale: Scales the maximum radius of the points, controlling blade length.
#         angular_scale: Standard deviation of the angular noise around the spiral centerline
#                        (controls blade thickness).
#         spiral_scale: Controls the rate at which blades spiral outwards. Higher values
#                       mean tighter spirals (angle changes more rapidly with radius).
#         seed: Optional random seed for reproducibility of numpy and torch operations.
#         device: Device to place the output tensor on (e.g., 'cpu', 'cuda').
#
#     Returns:
#         torch.Tensor: Tensor of batch_shape (n_samples, 2) containing the generated points.
#
#     Example:
#         >>> points = make_pinwheel_corrected(n_samples=1000, n_classes=6, seed=42)
#         >>> print(points.batch_shape)
#         torch.Size([1000, 2])
#         >>> # Can be plotted using matplotlib:
#         >>> # import matplotlib.pyplot as plt
#         >>> # plt.figure(figsize=(8, 8))
#         >>> # plt.scatter(points[:, 0], points[:, 1], s=5, alpha=0.6)
#         >>> # plt.title("Corrected Pinwheel")
#         >>> # plt.grid(True, alpha=0.3)
#         >>> # plt.axis('equal')
#         >>> # plt.show()
#     """
#     if seed is not None:
#         np.random.seed(seed)
#         # Seed torch as well if noise > 0 for reproducible noise addition
#         if noise > 0:
#             torch.manual_seed(seed)
#
#     all_points = []
#     samples_per_class = n_samples // n_classes
#     remainder = n_samples % n_classes
#
#     for class_idx in range(n_classes):
#         n_class_samples = samples_per_class + (1 if class_idx < remainder else 0)
#         if n_class_samples == 0:
#             continue
#
#         # --- Generate points for this class/blade ---
#
#         # 1. Base variable 't': Controls position along the spiral.
#         # Using sqrt(uniform) makes points denser near the center (radius=0).
#         # Range [0, 1]
#         t = np.sqrt(np.random.rand(n_class_samples))
#
#         # 2. Radius: Increases proportionally to 't', scaled by radial_scale.
#         radii = t * radial_scale
#
#         # 3. Angle: Composed of three parts:
#         #    a) Base angle for the class/blade
#         base_angle = class_idx * (2 * np.pi / n_classes)
#         #    b) Spiral term: Angle increases linearly with 't' (and thus radius).
#         #       Controlled by spiral_scale.
#         spiral_angle = spiral_scale * t
#         #    c) Angular noise: Adds thickness to the blade around the spiral centerline.
#         #       Controlled by angular_scale.
#         angle_noise = np.random.randn(n_class_samples) * angular_scale
#
#         # Total angle
#         thetas = base_angle + spiral_angle + angle_noise
#
#         # 4. Convert polar (radii, thetas) to Cartesian (x, y)
#         x = radii * np.cos(thetas)
#         y = radii * np.sin(thetas)
#
#         class_points = np.stack([x, y], axis=1)
#         all_points.append(class_points)
#
#     # Combine points from all classes into a single array
#     data = np.concatenate(all_points, axis=0).astype(np.float32)
#
#     # Shuffle points so samples from different classes are mixed
#     np.random.shuffle(data)
#
#     # Convert to torch tensor
#     tensor_data = torch.from_numpy(data).to(device)
#
#     # Add final additive Gaussian noise in Cartesian coordinates
#     if noise > 0:
#         # Ensure noise tensor is on the same device
#         noise_values = torch.randn_like(tensor_data) * noise
#         tensor_data += noise_values.to(tensor_data.device)  # Ensure device match
#
#     # Note: Removed the final centering and scaling from the original code.
#     # This version generates points centered around (0,0) by construction.
#     # If specific mean/std is required, apply it *after* calling this function.
#
#     return tensor_data
#
#
# def make_2d_grid(
#     n_samples_per_dim: int = 10,
#     range_limit: float = 1.0,
#     noise: float = 0.01,
#     device: Optional[Union[str, torch.device]] = None,
# ) -> torch.Tensor:
#     """Generates points on a 2D grid within [-range_limit, range_limit].
#
#     Creates a regular grid of points in a square region, with optional
#     Gaussian noise added to each point.
#
#     Args:
#         n_samples_per_dim: Number of points along each dimension. Total samples = n^2.
#         range_limit: Defines the square region [-lim, lim] x [-lim, lim].
#         noise: Standard deviation of Gaussian noise added to grid points.
#         device: Device to place the tensor on.
#
#     Returns:
#         torch.Tensor: Tensor of batch_shape (n_samples_per_dim**2, 2) containing the generated points.
#
#     Example:
#         >>> points = make_2d_grid(n_samples_per_dim=20, noise=0.02)
#         >>> print(points.batch_shape)
#         torch.Size([400, 2])
#     """
#     x_coords = np.linspace(-range_limit, range_limit, n_samples_per_dim)
#     y_coords = np.linspace(-range_limit, range_limit, n_samples_per_dim)
#     xv, yv = np.meshgrid(x_coords, y_coords)
#     X = np.vstack([xv.flatten(), yv.flatten()]).T.astype(np.float32)
#
#     tensor_data = _to_tensor(X, device=device)
#     tensor_data += torch.randn_like(tensor_data) * noise
#
#     return tensor_data
