import unittest

from fruit_sorting.simulation.mango_assets import classify, load_config


class MangoRulesTest(unittest.TestCase):
    def test_visual_dimensions_and_measured_weight_are_distinct(self):
        rules = load_config()["grading"]
        self.assertEqual(classify(rules, "clear", "vision_size", 0.11), "small")
        self.assertEqual(classify(rules, "clear", "weighed_mass", .110), "small")
        self.assertEqual(classify(rules, "clear", "simulation_mass", .650), "review")
        self.assertEqual(classify(rules, "visible_defect", "vision_size", .2), "reject")
        self.assertEqual(classify(rules, "uncertain", "vision_size", .12), "review")
