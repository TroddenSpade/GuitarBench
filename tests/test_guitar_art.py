from __future__ import annotations

import unittest

from guitarbench.guitar_art import render_guitar


class GuitarArtTests(unittest.TestCase):
    def test_all_pickup_layouts_render(self):
        for count in range(1, 5):
            with self.subTest(count=count):
                kinds = ["humbucker" if index % 2 == 0 else "single_coil" for index in range(count)]
                image = render_guitar(320, 210, kinds, "#352216")
                self.assertEqual(image.size, (320, 210))
                self.assertEqual(image.mode, "RGB")

    def test_render_is_deterministic(self):
        first = render_guitar(300, 180, ["humbucker", "humbucker"], "#352216")
        second = render_guitar(300, 180, ["humbucker", "humbucker"], "#352216")
        self.assertEqual(first.tobytes(), second.tobytes())


if __name__ == "__main__":
    unittest.main()
