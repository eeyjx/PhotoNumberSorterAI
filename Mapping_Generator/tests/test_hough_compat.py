"""Regression tests for old and new HoughLinesP return shapes."""
import unittest
from unittest.mock import patch
import numpy as np
import cv2
from PIL import Image
from table_geometry import _estimate_requirement_skew, split_measured_grid


class HoughCompatibility(unittest.TestCase):
    def test_global_and_local_deskew(self):
        gray = np.full((150, 300), 255, dtype=np.uint8)
        page = Image.fromarray(gray).convert('RGB')
        lines = np.array([[10, 25, 280, 25], [10, 65, 280, 65]], dtype=np.int32)
        for data in (lines, lines.reshape(-1, 1, 4), lines[0], None, np.empty((0, 4), np.int32)):
            with self.subTest(shape=getattr(data, 'shape', None)):
                with patch.object(cv2, 'HoughLinesP', return_value=data):
                    self.assertEqual(_estimate_requirement_skew(gray), 0.0)
                    crops = split_measured_grid(page, (0, 20, 300, 100), 2, [20, 60, 100])
                    self.assertEqual(len(crops), 2)
                    self.assertTrue(all(c.width == 300 and c.height > 0 for c in crops))


if __name__ == '__main__':
    unittest.main()
