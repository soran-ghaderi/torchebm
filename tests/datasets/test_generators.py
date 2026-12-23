"""Tests for the torchebm.datasets.generators module."""

import pytest
import torch
import numpy as np
from typing import Type

from torchebm.datasets.generators import (
    BaseSyntheticDataset,
    GaussianMixtureDataset,
    EightGaussiansDataset,
    TwoMoonsDataset,
    SwissRollDataset,
    CircleDataset,
    CheckerboardDataset,
    PinwheelDataset,
    GridDataset,
)


class TestBaseSyntheticDataset:
    """Tests for the BaseSyntheticDataset abstract base class behaviors."""

    def test_base_class_is_abstract(self):
        """Test that BaseSyntheticDataset cannot be instantiated directly."""
        with pytest.raises(TypeError):
            BaseSyntheticDataset(n_samples=100)

    def test_child_must_implement_generate_data(self):
        """Test that child classes must implement _generate_data method."""

        class BrokenDataset(BaseSyntheticDataset):
            # Intentionally does not implement _generate_data
            pass

        with pytest.raises(TypeError):
            BrokenDataset(n_samples=100)


@pytest.mark.parametrize(
    "dataset_class,required_params",
    [
        (
            GaussianMixtureDataset,
            {"n_samples": 100, "n_components": 4, "std": 0.1, "radius": 1.0},
        ),
        (EightGaussiansDataset, {"n_samples": 100, "std": 0.1, "scale": 2.0}),
        (TwoMoonsDataset, {"n_samples": 100, "noise": 0.1}),
        (SwissRollDataset, {"n_samples": 100, "noise": 0.1, "arclength": 2.0}),
        (CircleDataset, {"n_samples": 100, "noise": 0.1, "radius": 1.0}),
        (CheckerboardDataset, {"n_samples": 100, "range_limit": 3.0, "noise": 0.01}),
        (
            PinwheelDataset,
            {
                "n_samples": 100,
                "n_classes": 5,
                "noise": 0.1,
                "radial_scale": 1.0,
                "angular_scale": 0.1,
                "spiral_scale": 1.0,
            },
        ),
        (GridDataset, {"n_samples_per_dim": 10, "range_limit": 1.0, "noise": 0.01}),
    ],
)
class TestAllDatasets:
    """Tests for all dataset classes."""

    def test_dataset_initialization(self, dataset_class, required_params):
        """Test that dataset can be initialized with minimum required parameters."""
        dataset = dataset_class(**required_params)
        assert isinstance(dataset, dataset_class)

        # For grid dataset, n_samples is derived from n_samples_per_dim
        if dataset_class == GridDataset:
            expected_samples = required_params["n_samples_per_dim"] ** 2
        else:
            expected_samples = required_params["n_samples"]

        assert len(dataset) == expected_samples

    def test_dataset_get_data(self, dataset_class, required_params):
        """Test that get_data() returns a tensor with expected batch_shape."""
        dataset = dataset_class(**required_params)
        data = dataset.get_data()

        assert isinstance(data, torch.Tensor)
        assert data.dim() == 2
        assert data.shape[1] == 2  # All datasets should be 2D

        # For grid dataset, n_samples is derived from n_samples_per_dim
        if dataset_class == GridDataset:
            expected_samples = required_params["n_samples_per_dim"] ** 2
        else:
            expected_samples = required_params["n_samples"]

        assert data.shape[0] == expected_samples

    def test_dataset_getitem(self, dataset_class, required_params):
        """Test that __getitem__ returns individual points with expected batch_shape."""
        dataset = dataset_class(**required_params)

        # Test first item
        first_item = dataset[0]
        assert isinstance(first_item, torch.Tensor)
        assert first_item.dim() == 1
        assert first_item.shape[0] == 2

        # Test last item
        last_idx = len(dataset) - 1
        last_item = dataset[last_idx]
        assert isinstance(last_item, torch.Tensor)
        assert last_item.shape[0] == 2

        # Test out of bounds
        with pytest.raises(IndexError):
            dataset[len(dataset)]

    def test_dataset_len(self, dataset_class, required_params):
        """Test that __len__ returns expected number of samples."""
        dataset = dataset_class(**required_params)

        # For grid dataset, n_samples is derived from n_samples_per_dim
        if dataset_class == GridDataset:
            expected_samples = required_params["n_samples_per_dim"] ** 2
        else:
            expected_samples = required_params["n_samples"]

        assert len(dataset) == expected_samples

    def test_dataset_repr(self, dataset_class, required_params):
        """Test that __repr__ returns a string with class name."""
        dataset = dataset_class(**required_params)
        repr_str = repr(dataset)
        assert dataset_class.__name__ in repr_str

    def test_dataset_regenerate(self, dataset_class, required_params):
        """Test that regenerate() creates new data."""
        dataset = dataset_class(**required_params, seed=42)
        data1 = dataset.get_data().clone()
        dataset.regenerate(seed=43)
        data2 = dataset.get_data()

        # Data should be different with different seeds
        assert not torch.allclose(data1, data2)

        # Regenerating with same seed should produce same data
        dataset.regenerate(seed=42)
        data3 = dataset.get_data()
        assert torch.allclose(data1, data3)

    def test_dataset_device(self, dataset_class, required_params):
        """Test that dataset respects device parameter."""
        # Skip if CUDA is not available
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")

        # Generate on CPU
        dataset_cpu = dataset_class(**required_params, device="cpu")
        data_cpu = dataset_cpu.get_data()
        assert data_cpu.device.type == "cpu"

        # Generate on CUDA
        dataset_cuda = dataset_class(**required_params, device="cuda")
        data_cuda = dataset_cuda.get_data()
        assert data_cuda.device.type == "cuda"

    def test_dataset_dtype(self, dataset_class, required_params):
        """Test that dataset respects dtype parameter."""
        # Default should be float32
        dataset_default = dataset_class(**required_params)
        data_default = dataset_default.get_data()
        assert data_default.dtype == torch.float32

        # Explicit float64
        dataset_float64 = dataset_class(**required_params, dtype=torch.float64)
        data_float64 = dataset_float64.get_data()
        assert data_float64.dtype == torch.float64

    def test_dataset_seed(self, dataset_class, required_params):
        """Test that seed parameter guarantees reproducibility."""
        dataset1 = dataset_class(**required_params, seed=42)
        data1 = dataset1.get_data()

        dataset2 = dataset_class(**required_params, seed=42)
        data2 = dataset2.get_data()

        # Same seed should produce identical data
        assert torch.allclose(data1, data2)

        # Different seed should produce different data
        dataset3 = dataset_class(**required_params, seed=43)
        data3 = dataset3.get_data()
        assert not torch.allclose(data1, data3)

    @pytest.mark.parametrize("device", ["cpu", "cuda"])
    def test_dataset_seed_keeps_global_rng(self, dataset_class, required_params, device):
        """Test that a seeded dataset leaves the global random state unchanged."""
        if device == "cuda" and not torch.cuda.is_available():
            pytest.skip("CUDA not available")
        cpu_state = torch.get_rng_state()
        cuda_state = torch.cuda.get_rng_state() if device == "cuda" else None
        dataset_class(**required_params, device=device, seed=42)
        assert torch.equal(torch.get_rng_state(), cpu_state)
        if cuda_state is not None:
            assert torch.equal(torch.cuda.get_rng_state(), cuda_state)


def test_stored_batches_and_nearest_distances():
    data = TwoMoonsDataset(n_samples=20, seed=3)
    batch = data.get_batch(20, replacement=False)
    torch.testing.assert_close(batch.sort(dim=0).values, data.get_data().sort(dim=0).values)
    assert data.get_batch(100).shape == (100, 2)
    with pytest.raises(ValueError, match="batch_size"):
        data.get_batch(21, replacement=False)
    x = torch.randn(5, 2)
    torch.testing.assert_close(
        data.nearest_distances(x), torch.cdist(x, data.get_data()).min(1).values
    )


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("parity, remainder", [("even", 0), ("odd", 1)])
def test_checkerboard_fresh_batches(device, parity, remainder):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    board = CheckerboardDataset(
        n_samples=17, range_limit=1, cell_size=0.5, parity=parity, seed=42, device=device
    )
    stored = board.get_data().clone()
    points = board.sample(32768)
    assert points.device.type == device
    assert ((points >= -1) & (points < 1)).all()
    cells = ((points + 1) * 2).floor().long()
    assert (cells.sum(1) % 2 == remainder).all()
    counts = torch.bincount(4 * cells[:, 1] + cells[:, 0], minlength=16)
    fractions = board.cell_fractions(points)
    torch.testing.assert_close(fractions, counts[counts > 0] / len(points))
    torch.testing.assert_close(fractions, points.new_full((8,), 0.125), atol=0.01, rtol=0)
    torch.testing.assert_close(board.get_data(), stored)
    assert not torch.equal(board.sample(17), stored)
    board.regenerate()
    torch.testing.assert_close(board.sample(len(points)), points)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_checkerboard_low_precision_boundaries_and_counts(dtype):
    board = CheckerboardDataset(
        n_samples=160000, range_limit=1, cell_size=1, dtype=dtype, seed=1
    )
    torch.testing.assert_close(
        board.cell_fractions(board.get_data()).sum(), torch.tensor(1.0)
    )
    board = CheckerboardDataset(
        n_samples=16000, range_limit=1, cell_size=0.1, dtype=dtype, seed=1
    )
    assert ((board.get_data() / 0.1).floor().sum(1) % 2 == 1).all()


def test_checkerboard_partial_cells_and_outliers():
    board = CheckerboardDataset(n_samples=65536, range_limit=1.25, seed=4)
    fractions = board.cell_fractions(board.get_data())
    areas = fractions.new_tensor([0.25, 0.0625, 0.25, 1, 1, 0.25, 0.0625, 0.25])
    torch.testing.assert_close(fractions, areas / areas.sum(), rtol=0, atol=0.01)
    samples = torch.tensor([[-0.1, 0.1], [0.1, 0.1], [-1.5, 0.1], [0.1, 1.25]])
    assert board.cell_fractions(samples).sum() == 0.25


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_checkerboard_reflection_stays_inside_partial_cells(dtype):
    board = CheckerboardDataset(n_samples=65536, range_limit=1.25, dtype=dtype, seed=42)
    points = board.get_data()
    assert ((points >= -1.25) & (points < 1.25)).all()
    assert (points.floor().sum(dim=1) % 2 == 1).all()


@pytest.mark.parametrize("kwargs", [{"cell_size": 0}, {"range_limit": 0}, {"parity": "all"}])
def test_checkerboard_invalid_geometry(kwargs):
    with pytest.raises(ValueError):
        CheckerboardDataset(**kwargs)


def test_gaussian_mixture_labels_and_balanced_counts():
    data = GaussianMixtureDataset(n_samples=17, n_components=5, std=0, radius=0.5, seed=4)
    torch.testing.assert_close(data.get_data(), data.centers[data.labels])
    assert data.labels.bincount().tolist() == [4, 4, 3, 3, 3]
    torch.testing.assert_close(data.centers.norm(dim=1), torch.full((5,), 0.5))
    points, labels = data.sample(64, return_labels=True)
    torch.testing.assert_close(points, data.centers[labels])
    data.regenerate()
    torch.testing.assert_close(data.sample(64), points)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_weighted_gaussian_mixture(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    centers = torch.tensor([[0, 0], [0, 3], [0, -3]], device=device)
    data = GaussianMixtureDataset(centers=centers, weights=[0, 1, 3], std=0, seed=45)
    points, labels = data.sample(16384, return_labels=True)
    torch.testing.assert_close(points, centers[labels].float())
    shares, rms = data.mode_statistics(points)
    assert rms == 0
    assert shares[0] == 0
    torch.testing.assert_close(shares, data.weights, atol=0.015, rtol=0)
    torch.testing.assert_close(data.get_data(), data.centers[data.labels])


@pytest.mark.parametrize("weights", [[0, 0], [1, -1], [1], [float("nan"), 1]])
def test_invalid_mixture_weights(weights):
    with pytest.raises(ValueError, match="weights"):
        GaussianMixtureDataset(n_components=2, weights=weights)


def test_grid_meshgrid_matches_rectangular_bounds():
    grid = GridDataset(n_samples_per_dim=5, bounds=((-2, 4), (-1, 2)), noise=0)
    gx, gy = grid.meshgrid()
    torch.testing.assert_close(gx[:, 0], torch.linspace(-2, 4, 5))
    torch.testing.assert_close(gy[0], torch.linspace(-1, 2, 5))
    torch.testing.assert_close(torch.stack((gx, gy), dim=-1).view(-1, 2), grid.get_data())


def test_gaussian_mixture_parameter_validation():
    """Test parameter validation for GaussianMixtureDataset."""
    # Test that n_components must be positive
    with pytest.raises(ValueError):
        GaussianMixtureDataset(n_samples=100, n_components=0)

    # Test that std must be positive
    with pytest.raises(ValueError):
        GaussianMixtureDataset(n_samples=100, n_components=4, std=-0.1)


def test_pinwheel_parameter_validation():
    """Test parameter validation for PinwheelDataset."""
    # Test that n_classes must be positive
    with pytest.raises(ValueError):
        PinwheelDataset(n_samples=100, n_classes=0)


def test_grid_parameter_validation():
    """Test parameter validation for GridDataset."""
    # Test that n_samples_per_dim must be positive
    with pytest.raises(ValueError):
        GridDataset(n_samples_per_dim=0)


def test_n_samples_validation():
    """Test that n_samples must be positive for all datasets."""
    with pytest.raises(ValueError):
        GaussianMixtureDataset(n_samples=0)


class TestDataLoaderCompatibility:
    """Test compatibility with PyTorch DataLoader."""

    def test_dataloader_iteration(self):
        """Test that datasets work with DataLoader."""
        from torch.utils.data import DataLoader

        dataset = TwoMoonsDataset(n_samples=100, noise=0.05)
        dataloader = DataLoader(dataset, batch_size=10, shuffle=True)

        # Iterate through all batches
        total_samples = 0
        for batch in dataloader:
            assert isinstance(batch, torch.Tensor)
            assert batch.dim() == 2
            assert batch.shape[1] == 2
            total_samples += batch.shape[0]

        assert total_samples == 100


class TestDatasetSpecifics:
    """Test specific characteristics of each dataset type."""

    def test_eight_gaussians_center_precision(self):
        data = EightGaussiansDataset(n_samples=80, std=0, dtype=torch.float64, seed=42)
        centers, counts = data.get_data().unique(dim=0, return_counts=True)
        assert len(centers) == 8 and (counts == 10).all()
        torch.testing.assert_close(
            centers.norm(dim=1), centers.new_full((8,), data.scale), rtol=1e-14, atol=0
        )

    def test_swiss_roll_normalization(self):
        points = SwissRollDataset(seed=42).get_data()
        torch.testing.assert_close(points.mean(dim=0), points.new_zeros(2))
        torch.testing.assert_close(points.std(dim=0).mean(), points.new_tensor(0.5))
        for n in (1, 5):
            draw = SwissRollDataset(n_samples=n, arclength=0, noise=0).get_data()
            torch.testing.assert_close(draw, torch.zeros_like(draw))

    def test_circle_radius_and_angular_coverage(self):
        points = CircleDataset(n_samples=32768, radius=1.5, noise=0, seed=42).get_data()
        torch.testing.assert_close(points.norm(dim=1), points.new_full((len(points),), 1.5))
        angles = torch.atan2(points[:, 1], points[:, 0])
        counts = torch.histc(angles, bins=8, min=-torch.pi, max=torch.pi)
        torch.testing.assert_close(counts, counts.new_full((8,), 4096), rtol=0.08, atol=0)

    def test_two_moons_semicircles(self):
        points = TwoMoonsDataset(n_samples=101, noise=0).get_data()
        upper = points[:50]
        lower = points[50:] - points.new_tensor([1.0, 0.5])
        assert upper[:, 1].min() >= -1e-6 and lower[:, 1].max() <= 1e-6
        for arc in (upper, lower):
            torch.testing.assert_close(arc.norm(dim=1), arc.new_ones(len(arc)))

    def test_pinwheel_arm_spacing_and_balance(self):
        wheel = PinwheelDataset(n_samples=1000, noise=0, angular_scale=0, seed=42)
        points = wheel.get_data()
        radius = points.norm(dim=1) / wheel.radial_scale
        assert (radius <= 1).all()
        angle = torch.atan2(points[:, 1], points[:, 0]) - wheel.spiral_scale * radius
        arms = angle * wheel.n_classes / (2 * torch.pi)
        torch.testing.assert_close(arms, arms.round(), atol=1e-5, rtol=0)
        counts = (arms.round().long() % wheel.n_classes).bincount()
        assert len(counts) == wheel.n_classes and (counts == 200).all()

    def test_two_moons_shape(self):
        """Test that TwoMoonsDataset has expected moon batch_shape."""
        dataset = TwoMoonsDataset(n_samples=2000, noise=0.01, seed=42)
        data = dataset.get_data().cpu().numpy()

        # Simple test: check if points are distributed in upper and lower regions
        upper_region = data[data[:, 1] > 0.5]
        lower_region = data[data[:, 1] < 0]

        # Should have points in both regions
        assert len(upper_region) > 0
        assert len(lower_region) > 0

        # Upper region should be mostly on the left side
        assert np.mean(upper_region[:, 0]) < 0.5

        # Lower region should be mostly on the right side
        assert np.mean(lower_region[:, 0]) > 0.5

    def test_checkerboard_pattern(self):
        """Test that CheckerboardDataset has alternating pattern."""
        dataset = CheckerboardDataset(
            n_samples=10000, range_limit=3.0, noise=0.01, seed=42
        )
        data = dataset.get_data().cpu().numpy()

        # Scale down to integer grid and count points in cells
        grid_size = 6  # 3x3 grid on each side
        cell_counts = np.zeros((grid_size, grid_size))

        # Map points to grid cells
        for x, y in data:
            # Map from [-range_limit, range_limit] to [0, grid_size]
            grid_x = int((x + 3.0) * grid_size / 6.0)
            grid_y = int((y + 3.0) * grid_size / 6.0)

            # Ensure within bounds
            if 0 <= grid_x < grid_size and 0 <= grid_y < grid_size:
                cell_counts[grid_y, grid_x] += 1

        # Check alternating pattern by comparing neighboring cells
        for i in range(grid_size - 1):
            for j in range(grid_size - 1):
                # If cell has points, adjacent cells should have fewer
                if cell_counts[i, j] > 50:  # Arbitrary threshold for "has points"
                    assert cell_counts[i + 1, j] < 50 or cell_counts[i, j + 1] < 50

    def test_checkerboard_noise_zero(self):
        """Test that noise=0 keeps samples in valid checkerboard cells."""
        dataset = CheckerboardDataset(
            n_samples=10000, range_limit=3.0, noise=0.0, seed=42
        )
        data = dataset.get_data()

        cell_sum = torch.floor(data[:, 0]) + torch.floor(data[:, 1])

        assert torch.all(cell_sum % 2 != 0)

    def test_checkerboard_noise_blurs_boundaries(self):
        """Test that positive noise widens the sample spread."""
        clean_dataset = CheckerboardDataset(
            n_samples=10000, range_limit=3.0, noise=0.0, seed=42
        )
        noisy_dataset = CheckerboardDataset(
            n_samples=10000, range_limit=3.0, noise=0.1, seed=42
        )

        clean_data = clean_dataset.get_data()
        noisy_data = noisy_dataset.get_data()

        assert noisy_data.std() > clean_data.std()

    def test_grid_dimensions(self):
        """Test that GridDataset creates a grid with expected dimensions."""
        n_dim = 15
        dataset = GridDataset(n_samples_per_dim=n_dim, range_limit=1.0, noise=0)
        data = dataset.get_data()

        # Without noise, points should be exactly on a grid
        # Extract unique x and y coordinates
        unique_x = torch.unique(data[:, 0])
        unique_y = torch.unique(data[:, 1])

        assert len(unique_x) == n_dim
        assert len(unique_y) == n_dim


if __name__ == "__main__":
    pytest.main()
