import copy

import geopandas as gpd
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest
from libpysal import examples
from matplotlib.testing.decorators import image_comparison
from packaging.version import Version

from mapclassify import BoxPlot, EqualInterval, Quantiles, UserDefined
from mapclassify.legendgram import _legendgram

GPD_113_dev = Version(gpd.__version__).is_devrelease and Version(
    Version(gpd.__version__).base_version
) >= Version("1.1.2")


no_data_warning = pytest.warns(
    UserWarning,
    match="There is no data associated with the `ax`",
)


class TestLegendgram:
    def setup_method(self):
        np.random.seed(42)
        self.data = np.random.normal(0, 1, 100)
        self.classifier = EqualInterval(self.data, k=5)

    def test_legendgram_returns_axis(self):
        """Test that _legendgram returns a matplotlib axis"""
        _, ax = plt.subplots(figsize=(8, 6))
        with no_data_warning:
            histax = _legendgram(self.classifier, ax=ax)
        plt.close()

        assert isinstance(histax, matplotlib.axes.Axes)

    def test_legendgram_standalone(self):
        """Test that _legendgram works without providing an axis"""
        with no_data_warning:
            histax = _legendgram(self.classifier)
        plt.close()

        assert isinstance(histax, matplotlib.axes.Axes)

    def test_legendgram_inset_false(self):
        """Test that _legendgram works with inset=False"""
        _, ax = plt.subplots(figsize=(8, 6))
        with no_data_warning:
            histax = _legendgram(self.classifier, ax=ax, inset=False)
        plt.close()

        # When inset=False, histax should be the same as ax
        assert histax is ax

    def test_legendgram_clip(self):
        """Test that _legendgram applies clip parameter correctly"""
        _, ax = plt.subplots(figsize=(8, 6))
        clip_range = (-2, 2)
        with no_data_warning:
            histax = _legendgram(self.classifier, ax=ax, clip=clip_range)
        xlim = histax.get_xlim()
        plt.close()

        assert xlim[0] == clip_range[0]
        assert xlim[1] == clip_range[1]

    def test_legendgram_tick_params(self):
        """Test that _legendgram applies tick_params correctly"""
        _, ax = plt.subplots(figsize=(8, 6))
        custom_tick_params = {"labelsize": 20, "rotation": 45}
        with no_data_warning:
            _ = _legendgram(self.classifier, ax=ax, tick_params=custom_tick_params)
        plt.close()

    def test_legendgram_frameon(self):
        """Test that _legendgram applies frameon parameter correctly"""
        _, ax = plt.subplots(figsize=(8, 6))
        with no_data_warning:
            histax = _legendgram(self.classifier, ax=ax, frameon=True)
        is_frame_on = histax.get_frame_on()
        plt.close()

        assert is_frame_on

    def test_legendgram_custom_breaks_beyond_data_range(self):
        """Test legendgram with UserDefined breaks extending past data min/max."""
        rng = np.random.default_rng(42)
        data = (rng.gamma(5, 5, 300) / 100) - 0.12
        breaks = np.arange(-0.9, 0.9, 0.06)
        scheme = UserDefined(data, bins=breaks)
        cmap = matplotlib.colormaps["bwr"]

        _, ax = plt.subplots(figsize=(8, 6))
        histax = scheme.plot_legendgram(
            ax=ax, cmap=cmap, bins=50, clip=(-0.9, 0.9), vlines=True
        )
        xlim = histax.get_xlim()
        patches = histax.patches
        colors = [cmap(i) for i in np.linspace(0, 1, len(scheme.bins))]
        bin_edges = np.array(
            [p.get_x() for p in patches]
            + [patches[-1].get_x() + patches[-1].get_width()]
        )
        bucket_breaks = [0] + [
            min(np.searchsorted(bin_edges, i), len(patches)) for i in scheme.bins
        ]
        for c in range(len(scheme.bins)):
            for b in range(bucket_breaks[c], bucket_breaks[c + 1]):
                np.testing.assert_allclose(patches[b].get_facecolor(), colors[c])
        plt.close()

        assert isinstance(histax, matplotlib.axes.Axes)
        assert xlim == (-0.9, 0.9)

    def test_legendgram_all_breaks_above_data(self):
        """Test legendgram when all custom breaks exceed max(y)."""
        scheme = UserDefined(self.data, bins=[10.0, 20.0])
        cmap = matplotlib.colormaps["viridis"]

        _, ax = plt.subplots(figsize=(8, 6))
        histax = scheme.plot_legendgram(ax=ax, cmap=cmap, bins=20)
        expected_color = cmap(0.0)
        for patch in histax.patches:
            np.testing.assert_allclose(patch.get_facecolor(), expected_color)
        plt.close()

    def test_legendgram_boxplot_and_restricted_hist_range(self):
        """Test legendgram when classifier bins exceed histogram upper edge."""
        boxplot = BoxPlot(self.data)
        assert boxplot.bins[-1] > self.data.max()

        _, ax = plt.subplots(figsize=(8, 6))
        histax = boxplot.plot_legendgram(ax=ax, cmap="viridis")
        plt.close()
        assert isinstance(histax, matplotlib.axes.Axes)

        _, ax = plt.subplots(figsize=(8, 6))
        histax = self.classifier.plot_legendgram(
            ax=ax, cmap="viridis", range=(-1.0, 1.0)
        )
        plt.close()
        assert isinstance(histax, matplotlib.axes.Axes)

    ################################################################################
    #
    # * baseline images are initially generated in top directory `result_images/`
    # * they must be moved to the appropriate location within `mapclassify/tests/`
    #
    ################################################################################

    @image_comparison(["legendgram_default"], **pytest.image_comp_kws)
    def test_legendgram_default(self):
        """Test default legendgram appearance"""
        _, ax = plt.subplots(figsize=(8, 6))
        with no_data_warning:
            _legendgram(self.classifier, ax=ax)

    @image_comparison(["legendgram_vlines"], **pytest.image_comp_kws)
    def test_legendgram_vlines(self):
        """Test legendgram with vertical lines"""
        _, ax = plt.subplots(figsize=(8, 6))
        with no_data_warning:
            _legendgram(
                self.classifier, ax=ax, vlines=True, vlinecolor="red", vlinewidth=2
            )

    @image_comparison(["legendgram_cmap"], **pytest.image_comp_kws)
    def test_legendgram_cmap(self):
        """Test legendgram with custom colormap"""
        _, ax = plt.subplots(figsize=(8, 6))
        _legendgram(self.classifier, ax=ax, cmap="plasma")

    @image_comparison(["legendgram_cmap"], **pytest.image_comp_kws)
    def test_legendgram_cmap_class(self):
        """Test legendgram with custom colormap"""
        _, ax = plt.subplots(figsize=(8, 6))
        _legendgram(self.classifier, ax=ax, cmap=matplotlib.cm.plasma)

    @image_comparison(["legendgram_position"], **pytest.image_comp_kws)
    def test_legendgram_position(self):
        """Test legendgram with custom position"""
        _, ax = plt.subplots(figsize=(8, 6))
        with no_data_warning:
            _legendgram(
                self.classifier, ax=ax, loc="upper right", legend_size=("40%", "30%")
            )

    map_image_comp_kws = copy.deepcopy(pytest.image_comp_kws)
    map_image_comp_kws["tol"] = 2.14

    @image_comparison(["legendgram_map"], **map_image_comp_kws)
    def test_legendgram_map(self):
        """Test with geopandas map"""
        data = gpd.read_file(examples.get_path("south.shp")).to_crs(epsg=5070)
        ax = data.plot("DV80", k=10, scheme="Quantiles")
        classifier = Quantiles(data["DV80"].values, k=10)
        classifier.plot_legendgram(
            ax=ax, legend_size=("50%", "20%"), loc="upper left", clip=(2, 10)
        )
        ax.set_axis_off()

    @image_comparison(["legendgram_kwargs"], **pytest.image_comp_kws)
    def test_legendgram_kwargs(self):
        """Test legendgram keywords."""
        _, ax = plt.subplots(figsize=(8, 6))
        with no_data_warning:
            _legendgram(
                self.classifier,
                ax=ax,
                legend_size=("20%", "30%"),
                orientation="horizontal",
            )

    @image_comparison(["legendgram_most_recent_cmap"], **pytest.image_comp_kws, tol=3)
    def test_legendgram_most_recent_cmap(self):
        """Test most recent  colormap legendgram appearance"""
        data = gpd.read_file(examples.get_path("south.shp")).to_crs(epsg=5070)
        ax = data.plot("DV80", k=10, scheme="Quantiles", cmap="Blues")
        data.plot("DV80", ax=ax, k=10, scheme="Quantiles", cmap="Greens")
        classifier = Quantiles(data["DV80"].values, k=10)

        with pytest.warns(
            UserWarning,
            match=(
                "There are 2 unique colormaps associated with the axes. "
                "Defaulting to most recent colormap: 'Greens'"
            ),
        ):
            kwargs = {
                "ax": ax,
                "legend_size": ("50%", "20%"),
                "loc": "upper left",
                "clip": (2, 10),
            }
            classifier.plot_legendgram(**kwargs)
        ax.set_axis_off()
