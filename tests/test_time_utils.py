"""Run from the checkout's parent with python -m unittest discover -s nemo_python/tests."""

import unittest

import numpy as np
import xarray as xr

from nemo_python.utils import add_months, moving_average


class TestAddMonths(unittest.TestCase):
    def test_cross_year_in_both_directions(self):
        self.assertEqual(add_months(2000, 12, 1), (2001, 1))
        self.assertEqual(add_months(2001, 1, -1), (2000, 12))

    def test_multi_year_offsets_round_trip(self):
        for month in range(1, 13):
            for offset in (-37, -24, -13, 0, 13, 24, 37):
                with self.subTest(month=month, offset=offset):
                    year1, month1 = add_months(2000, month, offset)
                    self.assertIn(month1, range(1, 13))
                    self.assertEqual(12 * (year1 - 2000) + month1 - month, offset)
                    self.assertEqual(add_months(year1, month1, -offset), (2000, month))

    def test_xarray_date_components(self):
        # timeseries.py passes year and month extracted with .dt.
        date = xr.DataArray(np.datetime64('2001-01-01', 'ns'))
        year, month = add_months(date.dt.year, date.dt.month, -1)
        self.assertEqual((int(year), int(month)), (2000, 12))


class TestMovingAverage(unittest.TestCase):
    def test_one_sample_preserves_missing_values_and_coordinates(self):
        data = xr.DataArray([1., np.nan, 3.], dims='time',
                            coords={'time': [10, 20, 30]}, attrs={'units': 'K'})
        expected = data.copy(deep=True)
        result = moving_average(data, 1, dim='time', per_year=1)
        xr.testing.assert_identical(result, expected)
        xr.testing.assert_identical(data, expected)

    def test_larger_window_still_smooths(self):
        data = xr.DataArray([0., 6., 3., 0., 0.], dims='time_centered')
        result = moving_average(data, 3)
        np.testing.assert_allclose(result.values, [3., 3., 1.])


if __name__ == '__main__':
    unittest.main()
