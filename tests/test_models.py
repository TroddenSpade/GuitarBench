import unittest

from guitarbench.catalog import BODY_STYLES, generate_selector_map, pickup_positions, selector_combinations
from guitarbench.models import GuitarConfig, PickupConfig, SelectorPosition


class CatalogTests(unittest.TestCase):
    def test_common_selector_maps(self):
        two = selector_combinations(["neck", "bridge"], 3)
        self.assertEqual(two, [("neck",), ("neck", "bridge"), ("bridge",)])
        three = selector_combinations(["neck", "middle", "bridge"], 5)
        self.assertEqual(
            three,
            [("neck",), ("neck", "middle"), ("middle",), ("middle", "bridge"), ("bridge",)],
        )

    def test_selector_generation_has_requested_length(self):
        for pickup_count in range(1, 5):
            ids = list(pickup_positions(pickup_count))
            for positions in range(0, 7):
                generated = selector_combinations(ids, positions)
                self.assertEqual(len(generated), positions)
                self.assertTrue(all(set(item) <= set(ids) for item in generated))


class ModelTests(unittest.TestCase):
    def test_default_roundtrip(self):
        config = GuitarConfig.default()
        encoded = config.to_dict()
        decoded = GuitarConfig.from_dict(encoded)
        self.assertEqual(decoded.to_dict(), encoded)
        self.assertEqual(len(decoded.pickups), 2)
        self.assertEqual(len(decoded.selector_map), 3)

    def test_repairs_missing_and_invalid_values(self):
        config = GuitarConfig.from_dict(
            {
                "name": "",
                "pickups": [{"id": "neck", "position": "neck", "kind": "not-a-pickup", "dc_resistance": -4}],
                "selector_positions": 3,
                "selector_map": ["bad"],
                "coil_split": "invalid",
            }
        )
        self.assertEqual(config.name, "Imported Guitar")
        self.assertEqual(config.pickups[0].kind, "humbucker")
        self.assertIsNone(config.pickups[0].dc_resistance)
        self.assertEqual(config.coil_split, "none")
        self.assertEqual(len(config.selector_map), 3)

    def test_resize_keeps_neck_and_bridge(self):
        config = GuitarConfig.default()
        config.pickups[0].kind = "p90"
        config.replace_pickup_count(3)
        self.assertEqual(len(config.pickups), 3)
        self.assertEqual(config.pickups[0].kind, "p90")
        self.assertEqual(len(config.selector_map), 3)
        config.replace_pickup_count(2)
        self.assertEqual(len(config.pickups), 2)

    def test_selector_map_roundtrip(self):
        config = GuitarConfig.default()
        config.selector_map[1] = SelectorPosition("Custom Both", ["neck", "bridge"])
        value = config.to_dict()
        self.assertEqual(GuitarConfig.from_dict(value).selector_map[1].active_pickups, ["neck", "bridge"])

    def test_legacy_positional_constructor_is_preserved(self):
        config = GuitarConfig("Legacy", [], 3, []).validate()
        self.assertEqual(config.name, "Legacy")
        self.assertEqual(config.selector_positions, 3)
        self.assertEqual(config.body_style, "les_paul")
        self.assertEqual(len(config.pickups), 2)

    def test_body_style_roundtrip_and_repair(self):
        for style in BODY_STYLES:
            with self.subTest(style=style):
                config = GuitarConfig.default()
                config.body_style = style
                encoded = config.to_dict()
                self.assertEqual(encoded["body_style"], style)
                self.assertEqual(GuitarConfig.from_dict(encoded).body_style, style)
        repaired = GuitarConfig.from_dict({"body_style": "not-a-guitar"})
        self.assertEqual(repaired.body_style, "les_paul")


if __name__ == "__main__":
    unittest.main()
