"""
Unit tests for `land_use_config.py` and `land_use_geometry.py`.
"""

import unittest
import numpy as np

from LAND_USE_COVER_PIPELINE.land_use_config import (
    CONSOLIDATED_SUMMARY_COLUMNS,
    LandUseCoverConfig,
    map_raw_label_to_land_use,
)
from LAND_USE_COVER_PIPELINE.land_use_geometry import (
    calculate_agricultural_land_cover,
    calculate_bare_soil_fraction,
    calculate_impervious_surface_fraction,
    calculate_open_space_fraction,
    classify_dominant_land_use,
    compute_frame_land_use_metrics,
    compute_green_and_soil_chromatic_masks,
    detect_waterbody,
    extract_azimuthal_quadrant_crops,
)


class TestLandUseGeometry(unittest.TestCase):
    """Verify Impervious, Dominant Land Use, Bare Soil, Agricultural, Open Space, and Waterbody math."""

    def test_impervious_surface_fraction_full_and_non_sky(self):
        """Impervious surface must sum roads + buildings + sidewalks and expose both full-image and non-sky %."""
        pred = np.zeros((100, 100), dtype=np.uint8)
        pred[0:40, :] = 27   # Sky (40%)
        pred[40:60, :] = 17  # Building (20%)
        pred[60:80, :] = 13  # Road (20%)
        pred[80:90, :] = 15  # Sidewalk (10%)
        pred[90:100, :] = 30  # Vegetation (10%)

        imp_pct, bd = calculate_impervious_surface_fraction(pred, valid_mask=None)
        self.assertAlmostEqual(imp_pct, 50.0, places=2)
        self.assertEqual(bd["impervious_pixels"], 5000)
        self.assertEqual(bd["road_concrete_pixels"], 3000)
        self.assertEqual(bd["built_structure_pixels"], 2000)
        # Non-sky valid pixels = 6000; 5000/6000 = 83.33%
        self.assertAlmostEqual(bd["impervious_non_sky_pct"], 83.33, places=2)

    def test_bare_soil_vs_green_grass_chromatic_separation(self):
        """Exposed brown soil in `nature--terrain` (ID 29) must count as Bare Soil while bright green grass does not."""
        h, w = 100, 100
        pred = np.full((h, w), 27, dtype=np.uint8)
        pred[50:100, :] = 29  # Lower half is Terrain (ID 29)

        frame_bgr = np.zeros((h, w, 3), dtype=np.uint8)
        # Rows 50..75: bright green grass (B=30, G=190, R=40)
        frame_bgr[50:75, :] = (30, 190, 40)
        # Rows 75..100: brown exposed soil (B=50, G=95, R=145)
        frame_bgr[75:100, :] = (50, 95, 145)

        green_mask, soil_mask = compute_green_and_soil_chromatic_masks(frame_bgr, h, w)
        soil_pct, soil_px, _ = calculate_bare_soil_fraction(
            pred_classes=pred,
            valid_mask=None,
            green_mask=green_mask,
            earthen_soil_mask=soil_mask,
            bare_soil_min_y_ratio=0.45,
        )
        self.assertEqual(soil_px, 2500)
        self.assertAlmostEqual(soil_pct, 25.0, places=2)

    def test_agricultural_rural_gating_and_open_space_exclusion(self):
        """Rural scenes with low buildings count Agricultural cropland; dense urban scenes gate Agricultural to 0%."""
        h, w = 100, 200
        # Rural scene: Sky + wide green terrain/crop band
        pred_rural = np.full((h, w), 27, dtype=np.uint8)
        pred_rural[50:90, 10:190] = 29  # Terrain cropland (36% of image)

        agri_pct, agri_px, agri_mask = calculate_agricultural_land_cover(
            pred_classes=pred_rural,
            valid_mask=None,
            building_cutoff_pct=12.0,
            crop_min_y_ratio=0.48,
            min_component_area_px=200,
        )
        self.assertGreater(agri_pct, 30.0)
        self.assertEqual(agri_px, int(np.count_nonzero(agri_mask)))

        # Open space must exclude active cropland pixels
        open_pct, _, _ = calculate_open_space_fraction(
            pred_classes=pred_rural,
            valid_mask=None,
            agricultural_mask=agri_mask,
        )
        self.assertAlmostEqual(open_pct, 0.0, places=2)

        # Dense urban scene (> 20% buildings) must gate Agricultural to 0.0%
        pred_urban = pred_rural.copy()
        pred_urban[15:45, 0:160] = 17  # 24% Building
        agri_urban_pct, _, _ = calculate_agricultural_land_cover(
            pred_classes=pred_urban,
            valid_mask=None,
            building_cutoff_pct=12.0,
        )
        self.assertEqual(agri_urban_pct, 0.0)

    def test_waterbody_binary_detection_and_sky_reflection_guard(self):
        """Waterbody returns 'Yes' for valid below-horizon water, and 'No' for sky-zone reflections or tiny puddles."""
        # Case 1: Large below-horizon waterbody (ID 31)
        pred_water = np.zeros((100, 100), dtype=np.uint8)
        pred_water[55:85, 20:80] = 31  # 1800 px below horizon
        bin_yes, bd_yes, _ = detect_waterbody(pred_water, min_area_px=100)
        self.assertEqual(bin_yes, "Yes")
        self.assertEqual(bd_yes["waterbody_pixels"], 1800)

        # Case 2: False positive in upper sky zone (y < 0.42 * H)
        pred_sky_ref = np.zeros((100, 100), dtype=np.uint8)
        pred_sky_ref[5:30, 20:80] = 31
        bin_no_sky, _, _ = detect_waterbody(pred_sky_ref, min_area_px=100, min_y_ratio=0.42)
        self.assertEqual(bin_no_sky, "No")

        # Case 3: Low probability false positive
        prob_low = np.full((100, 100), 0.20, dtype=np.float32)
        bin_no_prob, _, _ = detect_waterbody(
            pred_water, water_prob_map=prob_low, min_area_px=100, prob_threshold=0.55
        )
        self.assertEqual(bin_no_prob, "No")

    def test_dominant_land_use_vlm_fusion_and_offline_fallback(self):
        """Verify VLM fusion picks Commercial/Industrial/Agricultural accurately and offline semantic fallback works."""
        pred = np.zeros((100, 200), dtype=np.uint8)
        pred[0:30, :] = 27
        pred[30:70, :] = 17  # Buildings
        pred[70:100, :] = 13  # Road
        pred[35:50, 20:50] = 35  # Billboard (commercial cue)

        # With VLM scores favoring Commercial
        cat, conf, _ = classify_dominant_land_use(
            pred,
            vlm_scores={"Residential": 0.25, "Commercial": 0.90, "Industrial": 0.15, "Agricultural": 0.05},
        )
        self.assertEqual(cat, "Commercial")
        self.assertGreater(conf, 0.5)

        # Offline fallback (vlm_scores=None)
        cat_off, conf_off, _ = classify_dominant_land_use(pred, vlm_scores=None)
        self.assertIn(cat_off, ["Residential", "Commercial", "Industrial", "Agricultural"])
        self.assertEqual(cat_off, "Commercial")
        self.assertGreater(conf_off, 0.0)

    def test_azimuthal_quadrant_crops_and_consolidated_columns(self):
        """Verify 4 azimuthal crops cover full width without top/bottom extremes and all 6 parameters exist in CSV schema."""
        pano = np.zeros((240, 480, 3), dtype=np.uint8)
        crops = extract_azimuthal_quadrant_crops(pano, y_top_ratio=0.15, y_bot_ratio=0.80, num_views=4)
        self.assertEqual(len(crops), 4)
        self.assertEqual(crops[0][0], 0)
        self.assertEqual(crops[-1][1], 480)
        self.assertEqual(crops[0][2].shape[1], 120)

        required_six = [
            "Impervious surface fraction",
            "Dominant land use",
            "Bare soil fraction",
            "Agricultural land cover (Rural)",
            "Open space",
            "Waterbody",
        ]
        for col in required_six:
            self.assertIn(col, CONSOLIDATED_SUMMARY_COLUMNS)

        self.assertEqual(map_raw_label_to_land_use("retail"), "Commercial")
        self.assertEqual(map_raw_label_to_land_use("farmland"), "Agricultural")


if __name__ == "__main__":
    unittest.main()
