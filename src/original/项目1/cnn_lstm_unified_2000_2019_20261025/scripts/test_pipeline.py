"""Small deterministic tests for temporal boundaries and target masking."""

import unittest

import numpy as np

import common as c


class TemporalSafetyTests(unittest.TestCase):
    def setUp(self):
        target = np.arange(480, dtype=np.float32).reshape(240, 2) + 1
        meteorology = np.broadcast_to(np.arange(8, dtype=np.float32), (240, 2, 8)).copy()
        features = c.assemble_features(meteorology, target)
        self.data = c.Dataset("station", target, features, np.arange(2), None, {}, {})
        self.means = np.zeros(11, dtype=np.float32)
        self.scales = np.ones(11, dtype=np.float32)

    def test_progressive_history_at_training_start(self):
        x, _ = c.build_batch(self.data, [120, 121, 131, 132], [0, 0, 0, 0],
                             self.means, self.scales, 120)
        np.testing.assert_array_equal(x[:, :-1, -1].sum(axis=1), [0, 1, 11, 12])
        self.assertTrue(np.all(x[0, :-1] == 0))
        self.assertTrue(np.all(x[:, -1, self.data.precip_channel] == 0))

    def test_current_target_cannot_affect_input(self):
        x1, _ = c.build_batch(self.data, [150], [0], self.means, self.scales, 120)
        self.data.features[150, 0, self.data.precip_channel] = 1000
        self.data.target[150, 0] = 9999
        x2, _ = c.build_batch(self.data, [150], [0], self.means, self.scales, 120)
        np.testing.assert_array_equal(x1, x2)

    def test_test_decade_cannot_affect_backcast_training_input(self):
        x1, _ = c.build_batch(self.data, [120, 121, 125], [0, 0, 0],
                              self.means, self.scales, 120)
        self.data.features[:120] = np.nan
        x2, _ = c.build_batch(self.data, [120, 121, 125], [0, 0, 0],
                              self.means, self.scales, 120)
        np.testing.assert_array_equal(x1, x2)

    def test_scaler_ignores_test_years(self):
        mean1, scale1 = c.fit_scaler(self.data, 2010, 2017)
        self.data.features[:120] = 99999
        self.data.features[216:] = -99999
        mean2, scale2 = c.fit_scaler(self.data, 2010, 2017)
        np.testing.assert_array_equal(mean1, mean2)
        np.testing.assert_array_equal(scale1, scale2)

    def test_real_missing_history_excludes_samples(self):
        self.data.features[138, 0, 0] = np.nan
        valid = c.valid_samples(self.data, 120)
        self.assertTrue(valid[120, 0])
        self.assertFalse(valid[138:151, 0].any())
        self.assertTrue(valid[151, 0])

    def test_first_test_month_has_no_fabricated_1999_history(self):
        x, _ = c.build_batch(self.data, [0, 1], [0, 0], self.means, self.scales, 0)
        np.testing.assert_array_equal(x[:, :-1, -1].sum(axis=1), [0, 1])


if __name__ == "__main__":
    unittest.main(verbosity=2)
