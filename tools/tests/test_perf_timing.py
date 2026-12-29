"""Check the timer that the Python perf scripts share."""

import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.append(str(Path(__file__).resolve().parents[2] / "oracle/lib"))
from perf_timing import mean_time_after_warmup


class PerfTimingTests(unittest.TestCase):
    def test_the_number_of_repeats_must_be_positive(self):
        for repeats in (0, -1):
            with self.subTest(repeats=repeats):
                call = mock.Mock()
                with self.assertRaisesRegex(ValueError, "repeats must be at least 1"):
                    mean_time_after_warmup(call, repeats)
                call.assert_not_called()

    def test_one_untimed_call_comes_before_the_repeats(self):
        call = mock.Mock(side_effect=[1, 2, 3, 4])
        _, result = mean_time_after_warmup(call, 3)
        self.assertEqual(result, 4)
