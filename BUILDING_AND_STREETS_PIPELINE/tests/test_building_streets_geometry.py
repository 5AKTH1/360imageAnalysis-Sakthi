"""
Unit tests for `building_streets_config.py` and `building_streets_geometry.py`.
"""

import unittest
import numpy as np

from BUILDING_AND_STREETS_PIPELINE.building_streets_config import (
    CONSOLIDATED_SUMMARY_COLUMNS,
    MAPILLARY_BUILDING_CLASS_IDS,
    MAPILLARY_EGO_VOID_CLASS_IDS,
    MAPILLARY_ROAD_CLASS_IDS,
    MAPILLARY_SIDEWALK_CURB_CLASS_IDS,
    MAPILLARY_SKY_CLASS_IDS,
    BuildingStreetsConfig,
    map_raw_label_to_morphology_class,
)
from BUILDING_AND_STREETS_PIPELINE.building_streets_geometry import (
    MORPH_ID_BUILDING,
    MORPH_ID_OTHER,
    MORPH_ID_ROAD,
    MORPH_ID_SIDEWALK,
    MORPH_ID_SKY,
    calculate_building_density,
    calculate_road_and_sidewalk_coverage,
    calculate_sky_view_factor,
    calculate_street_canyon_ratio,
    compute_frame_morphology_metrics,
    create_valid_pixel_mask,
    extract_building_instances,
    filter_morphology_segmentation_mask,
    merge_cylindrical_seam_buildings,
    setup_ego_polygon,
)


class TestBuildingStreetsGeometry(unittest.TestCase):
    """Verify class filtering, SVF, Building Density, 360° seam merging, and reserved parameters."""

    def test_target_class_filtering_ignores_unrelated_mapillary_classes(self):
        """Unrelated Mapillary Vistas classes (e.g., Car=55, Person=19, Vegetation=30) must map to MORPH_ID_OTHER."""
        pred = np.zeros((100, 200), dtype=np.uint8)
        pred[0:20, :] = 27    # Sky (ID 27)
        pred[20:50, :] = 17   # Building (ID 17)
        pred[50:70, :] = 13   # Road (ID 13)
        pred[70:80, :] = 15   # Sidewalk (ID 15)
        pred[80:90, :] = 55   # Car (ID 55 - unrelated, should be ignored)
        pred[90:100, :] = 30  # Vegetation (ID 30 - unrelated, should be ignored)

        filtered = filter_morphology_segmentation_mask(pred)
        self.assertTrue(np.all(filtered[0:20, :] == MORPH_ID_SKY))
        self.assertTrue(np.all(filtered[20:50, :] == MORPH_ID_BUILDING))
        self.assertTrue(np.all(filtered[50:70, :] == MORPH_ID_ROAD))
        self.assertTrue(np.all(filtered[70:80, :] == MORPH_ID_SIDEWALK))
        self.assertTrue(np.all(filtered[80:100, :] == MORPH_ID_OTHER))

    def test_building_density_calculation(self):
        """Building density (%) must equal (building_pixels / valid_pixels) * 100."""
        pred = np.zeros((100, 100), dtype=np.uint8)
        # Set 25% of pixels to Building (ID 17)
        pred[0:25, :] = 17
        density_pct, b_px, valid_px = calculate_building_density(pred, valid_mask=None)
        self.assertEqual(b_px, 2500)
        self.assertEqual(valid_px, 10000)
        self.assertAlmostEqual(density_pct, 25.0, places=2)

    def test_sky_view_factor_bounds_and_extremes(self):
        """SVF must be 1.0 when upper hemisphere is 100% sky, and 0.0 when no sky is present."""
        # Case 1: Entire upper hemisphere is Sky (ID 27)
        pred_all_sky = np.zeros((100, 200), dtype=np.uint8)
        pred_all_sky[:50, :] = 27
        svf_full_upper, breakdown = calculate_sky_view_factor(
            pred_all_sky, valid_mask=None, method="hemispherical_fisheye"
        )
        self.assertAlmostEqual(svf_full_upper, 1.0, places=4)
        self.assertAlmostEqual(breakdown["svf_upper_hemisphere"], 1.0, places=4)
        self.assertAlmostEqual(breakdown["svf_cos_weighted"], 1.0, places=4)
        self.assertAlmostEqual(breakdown["svf_full_image"], 0.5, places=4)

        # Case 2: No sky at all
        pred_no_sky = np.full((100, 200), 17, dtype=np.uint8)
        svf_zero, breakdown_zero = calculate_sky_view_factor(
            pred_no_sky, valid_mask=None, method="hemispherical_fisheye"
        )
        self.assertAlmostEqual(svf_zero, 0.0, places=4)
        self.assertEqual(breakdown_zero["sky_pixels"], 0)

    def test_cylindrical_seam_building_merge(self):
        """A building split across x=0 and x=W in a 360° panorama must be merged into a single building."""
        pred = np.zeros((200, 400), dtype=np.uint8)
        # Left edge component (x in [0, 20), y in [40, 120))
        pred[40:120, 0:20] = 17
        # Right edge component (x in [380, 400), y in [42, 118))
        pred[42:118, 380:400] = 17

        instances = extract_building_instances(
            pred_classes=pred,
            min_area_px=100,
            seam_margin_ratio=0.05,
        )
        self.assertEqual(len(instances), 1)
        expected_area = (80 * 20) + (76 * 20)
        self.assertEqual(instances[0]["pixel_area"], expected_area)

    def test_reserved_parameters_default_to_na_and_enable_when_configured(self):
        """
        Building height, Street width, Building setback, and Street canyon ratio (H/W)
        must default to 'N/A' when enable_geometry_estimates=False, and compute numeric
        values when enable_geometry_estimates=True.
        """
        pred = np.zeros((200, 400), dtype=np.uint8)
        pred[0:60, :] = 27           # Sky in upper hemisphere
        pred[50:140, 40:110] = 17    # Left building facade
        pred[55:145, 290:360] = 17   # Right building facade
        pred[140:190, 110:290] = 13  # Road in between

        # Default configuration (enable_geometry_estimates=False)
        cfg_default = BuildingStreetsConfig(
            min_building_component_area_px=100,
            enable_geometry_estimates=False,
        )
        metrics_default = compute_frame_morphology_metrics(pred, config=cfg_default)
        self.assertGreater(metrics_default["svf"], 0.0)
        self.assertGreater(metrics_default["building_density_pct"], 0.0)
        self.assertEqual(metrics_default["buildings_count"], 2)
        self.assertEqual(metrics_default["building_height_str"], "N/A")
        self.assertEqual(metrics_default["street_width_str"], "N/A")
        self.assertEqual(metrics_default["building_setback_str"], "N/A")
        self.assertEqual(metrics_default["street_canyon_ratio_str"], "N/A")

        # Enabled geometry configuration (enable_geometry_estimates=True)
        cfg_geom = BuildingStreetsConfig(
            min_building_component_area_px=100,
            enable_geometry_estimates=True,
        )
        metrics_geom = compute_frame_morphology_metrics(pred, config=cfg_geom)
        self.assertIsNotNone(metrics_geom["building_height_m"])
        self.assertIsNotNone(metrics_geom["street_width_m"])
        self.assertIsNotNone(metrics_geom["building_setback_m"])
        self.assertIsNotNone(metrics_geom["street_canyon_ratio"])
        self.assertNotEqual(metrics_geom["building_height_str"], "N/A")
        self.assertNotEqual(metrics_geom["street_canyon_ratio_str"], "N/A")

    def test_consolidated_summary_columns_include_all_six_parameters(self):
        """Verify all 6 parameters from Camera_parameters_rank.pdf are in CONSOLIDATED_SUMMARY_COLUMNS."""
        required_six = [
            "Sky View Factor (SVF)",
            "Building density",
            "Building height",
            "Street width",
            "Building setback",
            "Street canyon ratio (H/W)",
        ]
        for col in required_six:
            self.assertIn(col, CONSOLIDATED_SUMMARY_COLUMNS)

    def test_raw_label_mapping(self):
        self.assertEqual(
            map_raw_label_to_morphology_class("construction--structure--building"),
            "building",
        )
        self.assertEqual(map_raw_label_to_morphology_class("nature--sky"), "sky")
        self.assertEqual(
            map_raw_label_to_morphology_class("construction--flat--road"), "road"
        )
        self.assertIsNone(map_raw_label_to_morphology_class("object--vehicle--car"))


if __name__ == "__main__":
    unittest.main()
