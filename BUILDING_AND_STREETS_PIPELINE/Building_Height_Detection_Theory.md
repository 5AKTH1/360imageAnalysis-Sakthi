# Building Detection & Height Estimation — Conceptual & Theoretical Guide

## 1. Overview: What This Pipeline Does

The **Building & Streets Morphology Pipeline** analyzes street-level imagery to automatically identify buildings along a road corridor and estimate their physical height in metres—using only camera imagery (without requiring LiDAR sensors).

At a high level, the system works very much like human vision when standing on a street:
1. **Recognize the building**: First, your eyes separate the building wall from the road, the sidewalk, passing vehicles, trees, and the sky above.
2. **Look at where the building touches the ground**: By looking down at the base of the building and knowing your own eye level above the street, your brain naturally senses how far away the building is standing.
3. **Look up to the roofline**: Once you know how far away the building is, looking up at its top edge tells you how tall the building stands.

```mermaid
flowchart LR
    A["1. Street-Level Image<br/>(360° Stitch or Street View)"] --> B["2. AI Pixel Segmentation<br/>(OneFormer Model)"]
    B --> C["3. Building Base & Roof<br/>Boundary Extraction"]
    C --> D["4. Perspective & Horizon<br/>Height Estimation"]
    D --> E["5. Ground-Truth Verification<br/>(Google Earth Pro)"]
```

---

## 2. Step-by-Step Theory: How It Works

### Step 1: Capturing an Undistorted Street-Level View

When the survey vehicle drives down a road, six wide-angle lenses capture the surroundings in every direction. Before any analysis happens, the pipeline removes the fisheye lens curvature from each camera and blends all six views into a single, seamless **360° panorama**.

![Stitched 360° Street Panorama](output/Final_Static_Stitch.jpg)

Why this matters in theory:
- Raw wide-angle lenses bend straight building edges into curves.
- By undistorting the lenses first and aligning them to a level **horizon line** (the horizontal center of the image), vertical walls stay upright and every vertical position in the image corresponds to a true viewing angle above or below the camera's eye level.

---

### Step 2: Teaching the AI to See Buildings, Roads, and Sky (Semantic Segmentation)

Traditional object detectors only draw rough rectangular boxes around objects. For urban morphology and height measurement, a rough box is not enough—we need to know the exact pixels where the road ends, where the building wall begins, and where the roof meets the sky.

To achieve this, the pipeline uses **OneFormer**, a deep-learning **Semantic Segmentation** model trained on street scenes:
- Instead of just guessing bounding boxes, the model examines the entire image and labels **every individual pixel** by what surface it belongs to.
- Although the model knows 65 different urban categories (cars, pedestrians, trees, street lights, signs, etc.), our pipeline filters out all street clutter and keeps **only the four core urban structure layers**:
  - **Buildings** *(highlighted in Orange/Yellow)*
  - **Sky** *(highlighted in Sky Blue)*
  - **Road Surface** *(highlighted in Purple)*
  - **Sidewalk / Curb** *(highlighted in Soft Green)*

![360° Scene Segmentation and Building Detection](output/test_calibrated_pano_overlay.png)

In the image above:
- The **gray horizontal line** across the middle marks the **camera horizon** (eye level of the camera rig).
- The **dark shaded zone at the very bottom** masks out the survey vehicle's own roof so it does not interfere with road or building measurements.
- Connected regions of building pixels are grouped together into individual **Building Instances** (`Bldg #1`, `Bldg #2`, etc.), each with its own confidence score and pixel coverage.

---

### Step 3: How Building Height Is Estimated from a 2D Image

Once the AI has outlined the exact shape of a building facade, how does the pipeline turn flat pixels into a real-world height in metres?

![Single Building Detection and Height Estimation — Moti Towers](output/single_building_height_test.png)

The theory relies on **Perspective Geometry** and three simple reference points:

#### 1. The Fixed Camera Reference (Eye Level & Horizon)
The camera is mounted on the survey vehicle at a known, fixed height above the road surface (approximately **2 metres**). In the image, the **horizon line** represents objects that are exactly at that 2-metre camera eye level.
- Everything **below** the horizon line is closer to the ground.
- Everything **above** the horizon line rises higher than the camera.

#### 2. Finding Distance from the Building's Base (Ground Contact Point)
On a flat street, the bottom edge of a building rests on the ground plane:
- If a building is **very close** to the camera, its base appears low down near the bottom of the image (you have to look sharply downward to see where the wall meets the pavement).
- If a building is **far away**, its base appears higher up in the image, closer to the horizon line.

By locating the **bottom edge of the orange building box** (where the building facade meets the sidewalk/ground), the system determines the downward viewing angle from the 2-metre camera to the foot of the building. That angle tells the pipeline **how many metres away the building is standing** from the camera.

#### 3. Measuring Upward to the Roofline
Once the pipeline knows the horizontal ground distance to the building facade, it looks at the **top edge of the orange building box** (where the roof meets the sky):
- The pipeline measures how high above the horizon line the roof appears (the upward viewing angle).
- Combining **how far away the building stands** with **how high up the camera has to look to see the roof**, and adding the **2-metre height of the camera itself**, gives the total **Estimated Building Height in metres**.

> **In Simple Terms:**
> - **Bottom edge of the box** $\rightarrow$ tells us **how far away** the building is along the ground.
> - **Top edge of the box** $\rightarrow$ tells us **how tall** the building rises at that distance.
> - In the test case above (*Moti Towers*), OneFormer segmented the full facade with **96% confidence** and estimated the building height at **13.29 metres**.

---

### Step 4: How the Other Urban Morphology Parameters Connect to This

Using the exact same segmented layers, the pipeline also derives the surrounding street canyon characteristics:
- **Sky View Factor (SVF)**: Looks solely at the upper half of the panorama (above the horizon line) and measures how much of the overhead dome is open sky versus blocked by tall buildings and trees. A value near `1.0` means a wide-open sky; a lower value means an enclosed street canyon.
- **Building Density (%)**: Measures what percentage of the total street view is occupied by building facades.
- **Street Width & Building Setback**: Uses the ground positions of buildings on the left and right sides of the road to estimate how far back buildings sit from the road edge and the total width between opposing building rows.
- **Street Canyon Ratio (H/W)**: Compares the average building height against the width of the street to indicate how tightly enclosed the street corridor is.

---

## 3. Ground-Truth Verification Using Google Earth Pro

![Google Earth Pro Elevation Verification — Moti Towers, Perungudi](output/Google%20Earth%20Elevation.png)

### Context
To verify the accuracy of the camera-based building height estimation, the detected building (**Moti Towers**, located on Rajiv Gandhi Salai, Perungudi, Chennai — `12°57'46.53" N, 80°14'47.88" E`) was cross-checked in **Google Earth Pro** using the **3D Buildings (Photorealistic)** and **Street View** elevation layers.

From the Google Earth Pro status bar at the bottom-right of the verification view:
- **Street / Camera Ground Elevation (`eye alt`)**: `21 m`
- **Building Rooftop Point Elevation (`elev`)**: `34 m`
- **Reference Height Difference**: ~`13 m` (compared against the pipeline's automated estimate of **`13.29 m`**)

---

### Verification Notes & Observations *(To Be Completed)*

- **Test Location & Building Name**: 
  > *[Add details here...]*

- **Google Earth Pro Measurement Procedure**: 
  > *[Add steps on how the ground altitude and roof elevation were sampled in Google Earth Pro...]*

- **Comparison Table (Pipeline Output vs. Google Earth Pro)**:
  > *[Add comparison numbers and tolerance analysis here...]*

- **Key Observations & Conclusion**:
  > *[Add final remarks here...]*

