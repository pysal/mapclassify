import geopandas as gpd
import matplotlib
import numpy as np
import pytest
from shapely.geometry import box

import mapclassify

matplotlib.use("Agg")

VALUES = np.arange(1, 101, dtype=float) ** 2


@pytest.mark.parametrize(
    "classifier",
    [
        mapclassify.Quantiles(VALUES, k=3),
        mapclassify.BoxPlot(VALUES, hinge=3),
        mapclassify.Percentiles(VALUES, pct=[50, 100]),
        mapclassify.StdMean(VALUES, multiples=[-1, 1]),
        mapclassify.PrettyBreaks(VALUES),
    ],
    ids=lambda c: c.name,
)
def test_plot_uses_classifier_bins(classifier):
    gdf = gpd.GeoDataFrame(geometry=[box(i, 0, i + 1, 1) for i in range(100)])

    _, ax = classifier.plot(gdf, legend=True, legend_kwds={"fmt": "{:.2f}"})

    uppers = [t.get_text().split(",")[1].strip() for t in ax.get_legend().get_texts()]
    assert uppers == [f"{b:.2f}" for b in classifier.bins]


@pytest.mark.parametrize("inplace", [True, False])
def test_head_tail_breaks_update(inplace):
    classifier = mapclassify.HeadTailBreaks([1, 2, 3, 10, 50])

    updated = classifier.update([100], inplace=inplace)

    expected = mapclassify.HeadTailBreaks([100, 1, 2, 3, 10, 50])
    np.testing.assert_allclose((updated or classifier).bins, expected.bins)


def test_head_tail_breaks_rolling():
    classifier = mapclassify.HeadTailBreaks.make(rolling=True)

    np.testing.assert_array_equal(
        classifier(VALUES), mapclassify.HeadTailBreaks(VALUES).yb
    )


@pytest.mark.parametrize("inplace", [True, False])
def test_user_defined_update_keeps_lowest(inplace):
    classifier = mapclassify.UserDefined(np.arange(10.0), [3, 9], lowest=-5)

    updated = classifier.update(np.array([1.0]), inplace=inplace)

    assert (updated or classifier).lowest == -5
