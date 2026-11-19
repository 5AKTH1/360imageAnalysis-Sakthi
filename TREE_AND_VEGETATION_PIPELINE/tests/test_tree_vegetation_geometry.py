"""
Unit tests for `tree_vegetation_config.py` and `tree_vegetation_geometry.py`.
"""

import unittest
import numpy as np

from TREE_AND_VEGETATION_PIPELINE.tree_vegetation_config import (
    CONSOLIDATED_SUMMARY_COLUMNS,
    TreeVegetationConfig,
    map_raw_label_to_vegetation_class,
)
from TREE_AND_VEGETATION_PIPELINE.tree_vegetation_geometry import (
    VEG_ID_BUILDING,
    VEG_ID_CANOPY,
    VEG_ID_GREEN_TERRAIN,
    VEG_ID_OTHER,
    VEG_ID_SKY,
    calculate_green_view_index,
    calculate_plantation_coverage,
    calculate_tree_canopy_cover,
    compute_frame_vegetation_metrics,
    compute_green_chromatic_mask,
    extract_tree_instances,
    filter_vegetation_segmentation_mask,
)


class TestTreeVegetationGeometry(unittest.TestCase):
    """Verify class filtering, GVI, Tree Canopy Cover, Crown Delineation, 360° seam merging, and Plantation."""

    def test_target_class_filtering_ignores_unrelated_mapillary_classes(self):
        """Unrelated Mapillary Vistas classes (e.g., Car=55, Road=13, Person=19) must map to VEG_ID_OTHER."""
        pred = np.zeros((100, 200), dtype=np.uint8)
        pred[0:20, :] = 27    # Sky (ID 27)
        pred[20:50, :] = 30   # Vegetation / Tree Canopy (ID 30)
        pred[50:65, :] = 29   # Terrain / Grass (ID 29)
        pred[65:75, :] = 17   # Building (ID 17)
        pred[75:90, :] = 13   # Road (ID 13 - unrelated, should be ignored)
        pred[90:100, :] = 55  # Car (ID 55 - unrelated, should be ignored)

        filtered = filter_vegetation_segmentation_mask(pred)
        self.assertTrue(np.all(filtered[0:20, :] == VEG_ID_SKY))
        self.assertTrue(np.all(filtered[20:50, :] == VEG_ID_CANOPY))
        self.assertTrue(np.all(filtered[50:65, :] == VEG_ID_GREEN_TERRAIN))
        self.assertTrue(np.all(filtered[65:75, :] == VEG_ID_BUILDING))
        self.assertTrue(np.all(filtered[75:100, :] == VEG_ID_OTHER))

    def test_green_view_index_and_canopy_cover_calculation(self):
        """GVI (%) must sum woody vegetation (ID 30) + green terrain (ID 29), while Canopy Cover (%) counts elevated ID 30."""
        pred = np.zeros((100, 100), dtype=np.uint8)
        pred[10:35, :] = 30  # 25% Elevated Woody Tree Canopy (ID 30)
        pred[60:70, :] = 29  # 10% Green Terrain / Grass (ID 29)

        gvi_pct, gvi_bd = calculate_green_view_index(pred, valid_mask=None)
        self.assertEqual(gvi_bd["woody_vegetation_pixels"], 2500)
        self.assertEqual(gvi_bd["green_terrain_pixels"], 1000)
        self.assertEqual(gvi_bd["vegetation_pixels"], 3500)
        self.assertAlmostEqual(gvi_pct, 35.0, places=2)

        canopy_pct, can_bd = calculate_tree_canopy_cover(
            pred, valid_mask=None, method="full_image"
        )
        self.assertEqual(can_bd["canopy_pixels"], 2500)
        self.assertAlmostEqual(canopy_pct, 25.0, places=2)
        self.assertAlmostEqual(can_bd["canopy_upper_hemisphere_pct"], 50.0, places=2)

    def test_chromatic_green_filter_rejects_brown_soil_on_terrain(self):
        """Brown dirt pixels labeled as `nature--terrain` (ID 29) must be rejected by ExG/HSV filter."""
        h, w = 60, 60
        pred = np.full((h, w), 29, dtype=np.uint8)  # All Terrain (ID 29)
        frame_bgr = np.zeros((h, w, 3), dtype=np.uint8)
        # Top half: bright green grass (B=30, G=190, R=40)
        frame_bgr[:30, :] = (30, 190, 40)
        # Bottom half: brown dirt/soil (B=60, G=90, R=130)
        frame_bgr[30:, :] = (60, 90, 130)

        green_mask = compute_green_chromatic_mask(frame_bgr, h, w, enable_filter=True)
        gvi_pct, gvi_bd = calculate_green_view_index(
            pred, valid_mask=None, green_chromatic_mask=green_mask
        )
        self.assertAlmostEqual(gvi_pct, 50.0, places=2)
        self.assertEqual(gvi_bd["green_terrain_pixels"], 1800)

    def test_watershed_crown_splitting_separates_touching_trees(self):
        """A wide contiguous row of 3 touching tree crowns with saddle dips must split into 3 trees."""
        pred = np.zeros((200, 400), dtype=np.uint8)
        # Base connecting foliage band from x=40..280, y=75..120
        pred[75:120, 40:280] = 30
        # 3 distinct tree crown peaks rising above the band
        pred[35:75, 50:105] = 30   # Tree 1 crown peak
        pred[30:75, 130:190] = 30  # Tree 2 crown peak
        pred[38:75, 215:270] = 30  # Tree 3 crown peak

        trees_watershed = extract_tree_instances(
            pred_classes=pred,
            min_area_px=200,
            min_crown_peak_distance_px=45,
            method="watershed_crown",
        )
        self.assertEqual(len(trees_watershed), 3)

        trees_cc = extract_tree_instances(
            pred_classes=pred,
            min_area_px=200,
            method="connected_components",
        )
        self.assertEqual(len(trees_cc), 1)

    def test_cylindrical_seam_tree_merge(self):
        """A tree split across x=0 and x=W in a 360° panorama must be merged into a single tree."""
        pred = np.zeros((200, 400), dtype=np.uint8)
        pred[40:120, 0:20] = 30
        pred[42:118, 380:400] = 30

        instances = extract_tree_instances(
            pred_classes=pred,
            min_area_px=100,
            seam_margin_ratio=0.05,
        )
        self.assertEqual(len(instances), 1)
        expected_area = (80 * 20) + (76 * 20)
        self.assertEqual(instances[0]["pixel_area"], expected_area)

    def test_plantation_rural_vs_urban_context_gating(self):
        """Plantation (Rural) (%) must compute contiguous green belts in rural scenes and gate to 0% in dense urban canyons."""
        # Case 1: Rural scene (0% buildings, large contiguous vegetation + green terrain stand)
        pred_rural = np.zeros((200, 400), dtype=np.uint8)
        pred_rural[0:80, :] = 27         # Sky
        pred_rural[60:140, 20:320] = 30  # Wide rural plantation belt

        cfg = TreeVegetationConfig(
            min_tree_component_area_px=100,
            enable_ego_polygon=False,
        )
        metrics_rural = compute_frame_vegetation_metrics(pred_rural, config=cfg)
        self.assertGreater(metrics_rural["plantation_pct"], 20.0)

        # Case 2: Dense urban scene (> 25% building pixels)
        pred_urban = pred_rural.copy()
        pred_urban[20:100, 0:300] = 17  # 30% Building facade
        plat_pct, plat_px, _ = calculate_plantation_coverage(
            pred_urban, urban_building_density_cutoff_pct=18.0
        )
        self.assertEqual(plat_pct, 0.0)
        self.assertEqual(plat_px, 0)

    def test_consolidated_summary_columns_include_all_four_parameters(self):
        """Verify all 4 parameters from Camera_parameters_rank.pdf are in CONSOLIDATED_SUMMARY_COLUMNS."""
        required_four = [
            "Green View Index (GVI)",
            "Tree canopy cover",
            "Tree count",
            "Plantation (Rural)",
        ]
        for col in required_four:
            self.assertIn(col, CONSOLIDATED_SUMMARY_COLUMNS)

    def test_raw_label_mapping(self):
        self.assertEqual(
            map_raw_label_to_vegetation_class("nature--vegetation"),
            "tree_canopy",
        )
        self.assertEqual(
            map_raw_label_to_vegetation_class("nature--terrain"),
            "green_terrain",
        )
        self.assertIsNone(map_raw_label_to_vegetation_class("object--vehicle--car"))


if __name__ == "__main__":
    unittest.main()
