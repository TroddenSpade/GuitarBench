from __future__ import annotations

import unittest

from guitarbench.catalog import BODY_STYLES
from guitarbench.guitar_art import render_guitar


class GuitarArtTests(unittest.TestCase):
    def test_all_pickup_layouts_render(self):
        for count in range(1, 5):
            with self.subTest(count=count):
                kinds = ["humbucker" if index % 2 == 0 else "single_coil" for index in range(count)]
                image = render_guitar(320, 210, kinds, "#352216")
                self.assertEqual(image.size, (320, 210))
                self.assertEqual(image.mode, "RGB")

    def test_every_body_style_renders_a_distinct_shape(self):
        images = {}
        for style in BODY_STYLES:
            with self.subTest(style=style):
                image = render_guitar(320, 210, ["humbucker", "humbucker"], "#352216", style)
                self.assertEqual(image.size, (320, 210))
                images[style] = image.tobytes()
        self.assertEqual(len(set(images.values())), len(BODY_STYLES))

    def test_render_is_deterministic(self):
        first = render_guitar(300, 180, ["humbucker", "humbucker"], "#352216")
        second = render_guitar(300, 180, ["humbucker", "humbucker"], "#352216")
        self.assertEqual(first.tobytes(), second.tobytes())


if __name__ == "__main__":
    unittest.main()
