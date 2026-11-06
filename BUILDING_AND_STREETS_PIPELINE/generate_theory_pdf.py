"""
Converts Building_Height_Detection_Theory.md into a publication-quality PDF
with embedded base64 images and responsive print styling via headless Microsoft Edge.
"""

import base64
import os
import subprocess
import sys

BASE_DIR = r"d:\MUMMAS\360ImageAnalysis_Vishwak\BUILDING_AND_STREETS_PIPELINE"
HTML_OUT = os.path.join(BASE_DIR, "Building_Height_Detection_Theory.html")
PDF_OUT = os.path.join(BASE_DIR, "Building_Height_Detection_Theory.pdf")

def img_to_b64(rel_path):
    full_path = os.path.join(BASE_DIR, rel_path)
    if not os.path.exists(full_path):
        print(f"Warning: image not found {full_path}")
        return ""
    mime = "image/png" if rel_path.lower().endswith(".png") else "image/jpeg"
    with open(full_path, "rb") as f:
        data = base64.b64encode(f.read()).decode("utf-8")
    return f"data:{mime};base64,{data}"

img_stitch = img_to_b64("output/Final_Static_Stitch.jpg")
img_pano_overlay = img_to_b64("output/test_calibrated_pano_overlay.png")
img_moti_height = img_to_b64("output/single_building_height_test.png")
img_google_earth = img_to_b64("output/Google Earth Elevation.png")

html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Building Detection & Height Estimation — Conceptual & Theoretical Guide</title>
<style>
    @page {{
        size: A4 portrait;
        margin: 15mm 14mm 15mm 14mm;
        @bottom-right {{
            content: counter(page);
            font-size: 9pt;
            color: #64748b;
        }}
    }}

    * {{
        box-sizing: border-box;
    }}

    body {{
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
        color: #1e293b;
        background: #ffffff;
        line-height: 1.55;
        font-size: 10pt;
        margin: 0;
        padding: 0;
    }}

    /* Title & Header Banner */
    .header-banner {{
        border-bottom: 2px solid #2563eb;
        padding-bottom: 12px;
        margin-bottom: 20px;
    }}

    .header-tag {{
        display: inline-block;
        background: #eff6ff;
        color: #1d4ed8;
        font-size: 8.5pt;
        font-weight: 600;
        padding: 3px 10px;
        border-radius: 4px;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-bottom: 6px;
        border: 1px solid #bfdbfe;
    }}

    h1 {{
        font-size: 19pt;
        font-weight: 700;
        color: #0f172a;
        margin: 0 0 6px 0;
        line-height: 1.25;
    }}

    .subtitle {{
        font-size: 10pt;
        color: #475569;
        margin: 0;
    }}

    h2 {{
        font-size: 13pt;
        font-weight: 700;
        color: #1e3a8a;
        border-bottom: 1.5px solid #e2e8f0;
        padding-bottom: 5px;
        margin-top: 22px;
        margin-bottom: 12px;
        page-break-after: avoid;
        break-after: avoid;
    }}

    h3 {{
        font-size: 11pt;
        font-weight: 650;
        color: #0f172a;
        margin-top: 16px;
        margin-bottom: 8px;
        page-break-after: avoid;
        break-after: avoid;
    }}

    h4 {{
        font-size: 10pt;
        font-weight: 600;
        color: #334155;
        margin-top: 10px;
        margin-bottom: 4px;
        page-break-after: avoid;
        break-after: avoid;
    }}

    p {{
        margin: 0 0 10px 0;
        text-align: justify;
    }}

    ul, ol {{
        margin: 0 0 12px 0;
        padding-left: 20px;
    }}

    li {{
        margin-bottom: 4px;
    }}

    /* Workflow Diagram */
    .flow-container {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 6px;
        margin: 14px 0 18px 0;
        page-break-inside: avoid;
        break-inside: avoid;
    }}

    .flow-card {{
        flex: 1;
        background: #f8fafc;
        border: 1px solid #cbd5e1;
        border-top: 3px solid #2563eb;
        border-radius: 6px;
        padding: 8px 6px;
        text-align: center;
        box-shadow: 0 1px 2px rgba(0,0,0,0.03);
    }}

    .flow-card .num {{
        font-size: 7.5pt;
        font-weight: 700;
        color: #2563eb;
        text-transform: uppercase;
        display: block;
        margin-bottom: 2px;
    }}

    .flow-card .title {{
        font-size: 8.5pt;
        font-weight: 650;
        color: #0f172a;
        line-height: 1.2;
    }}

    .flow-card .desc {{
        font-size: 7.5pt;
        color: #64748b;
        margin-top: 3px;
        line-height: 1.2;
    }}

    .flow-arrow {{
        color: #94a3b8;
        font-size: 14pt;
        font-weight: bold;
        user-select: none;
    }}

    /* Figures and Images */
    .figure-block {{
        margin: 12px 0 16px 0;
        text-align: center;
        page-break-inside: avoid;
        break-inside: avoid;
    }}

    .figure-block img {{
        max-width: 100%;
        height: auto;
        border-radius: 6px;
        border: 1px solid #cbd5e1;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
        display: block;
        margin: 0 auto;
    }}

    .figure-caption {{
        font-size: 8.5pt;
        color: #475569;
        font-style: italic;
        margin-top: 6px;
    }}

    /* Callout Box */
    .callout {{
        background: #f0fdf4;
        border-left: 4px solid #16a34a;
        border-radius: 0 6px 6px 0;
        padding: 10px 14px;
        margin: 12px 0;
        page-break-inside: avoid;
        break-inside: avoid;
    }}

    .callout-title {{
        font-size: 9.5pt;
        font-weight: 700;
        color: #15803d;
        margin-bottom: 4px;
        display: flex;
        align-items: center;
        gap: 6px;
    }}

    .callout p {{
        margin: 0 0 6px 0;
    }}
    .callout p:last-child {{
        margin-bottom: 0;
    }}

    .callout-blue {{
        background: #eff6ff;
        border-left: 4px solid #2563eb;
    }}

    .callout-blue .callout-title {{
        color: #1e40af;
    }}

    /* Verification Box / User Editable Section */
    .edit-box {{
        background: #f8fafc;
        border: 1px dashed #94a3b8;
        border-radius: 6px;
        padding: 12px 14px;
        margin: 10px 0;
        page-break-inside: avoid;
        break-inside: avoid;
    }}

    .edit-placeholder {{
        color: #64748b;
        font-style: italic;
        font-size: 9pt;
        min-height: 42px;
        line-height: 1.5;
        border-left: 3px solid #cbd5e1;
        padding-left: 10px;
        margin: 6px 0 12px 0;
    }}

    .section-block {{
        page-break-inside: avoid;
        break-inside: avoid;
    }}

    .page-break {{
        page-break-before: always;
        break-before: always;
    }}

    /* Tags for visual classes */
    .badge {{
        display: inline-block;
        padding: 2px 7px;
        border-radius: 4px;
        font-size: 8pt;
        font-weight: 600;
        margin-right: 4px;
    }}
    .badge-bldg {{ background: #ffedd5; color: #c2410c; border: 1px solid #fed7aa; }}
    .badge-sky {{ background: #e0f2fe; color: #0369a1; border: 1px solid #bae6fd; }}
    .badge-road {{ background: #f3e8ff; color: #7e22ce; border: 1px solid #e9d5ff; }}
    .badge-sidewalk {{ background: #dcfce7; color: #15803d; border: 1px solid #bbf7d0; }}

</style>
</head>
<body>

<div class="header-banner">
    <div class="header-tag">Urban Morphology & Computer Vision Pipeline</div>
    <h1>Building Detection & Height Estimation</h1>
    <div class="subtitle">A Purely Camera-Based Perspective & Semantic AI Approach (Theory Guide)</div>
</div>

<h2>1. Overview: What This Pipeline Does</h2>
<p>
    The <strong>Building & Streets Morphology Pipeline</strong> analyzes street-level optical imagery to automatically identify building facades along an urban road corridor and estimate their physical height in metres—operating entirely on optical camera imagery without requiring expensive LiDAR scanners.
</p>
<p>
    At a conceptual level, this approach directly mirrors natural <strong>human visual perception</strong> when standing on a street:
</p>
<ol>
    <li><strong>Recognize the building:</strong> Your eyes immediately separate the vertical building facade from the road surface, sidewalks, passing vehicles, trees, and the open sky above.</li>
    <li><strong>Locate where the building touches the ground:</strong> By looking downward toward the base of the building and knowing your own eye-level height above the street, your brain intuitively estimates how far away the building is standing.</li>
    <li><strong>Look upward to the roofline:</strong> Knowing how far away the building is, looking upward to its highest roof edge immediately conveys how tall the building stands.</li>
</ol>

<!-- Visual Pipeline Flowchart -->
<div class="flow-container">
    <div class="flow-card">
        <span class="num">Step 1</span>
        <div class="title">Optical Capture</div>
        <div class="desc">360° Undistorted Stitch</div>
    </div>
    <div class="flow-arrow">&rarr;</div>
    <div class="flow-card">
        <span class="num">Step 2</span>
        <div class="title">AI Segmentation</div>
        <div class="desc">OneFormer Pixel Classes</div>
    </div>
    <div class="flow-arrow">&rarr;</div>
    <div class="flow-card">
        <span class="num">Step 3</span>
        <div class="title">Boundary Analysis</div>
        <div class="desc">Ground Base & Roof Top</div>
    </div>
    <div class="flow-arrow">&rarr;</div>
    <div class="flow-card">
        <span class="num">Step 4</span>
        <div class="title">Perspective Height</div>
        <div class="desc">Horizon & Ray Geometry</div>
    </div>
    <div class="flow-arrow">&rarr;</div>
    <div class="flow-card">
        <span class="num">Step 5</span>
        <div class="title">Verification</div>
        <div class="desc">Google Earth Pro</div>
    </div>
</div>

<h2>2. Step-by-Step Theory: How It Works</h2>

<h3>Step 1: Capturing an Undistorted Street-Level View</h3>
<p>
    As the survey vehicle traverses a road, an array of calibrated wide-angle cameras captures the surrounding urban environment in every direction. Before any AI analysis takes place, the pipeline removes all optical fisheye lens distortion and seamlessly stitches the views into a single, cohesive <strong>360° equirectangular panorama</strong>.
</p>

<div class="figure-block">
    <img src="{img_stitch}" alt="Stitched 360 Street Panorama">
    <div class="figure-caption">Figure 1: Full 360° spherical stitched panorama after omnidirectional lens undistortion and horizon alignment.</div>
</div>

<p><strong>Why this step is critical in theory:</strong></p>
<ul>
    <li>Wide-angle camera lenses naturally bend straight architectural lines into convex curves. Undistorting them restores true perspective geometry so vertical walls stay straight and plumb.</li>
    <li>Calibrating the image to an exact <strong>horizon line</strong> (the horizontal centerline of the panorama) ensures that every vertical pixel position directly corresponds to a true physical elevation angle above or below the camera's eye level.</li>
</ul>

<div class="page-break"></div>

<h3>Step 2: Teaching the AI to See Buildings, Roads, and Sky (Semantic Segmentation)</h3>
<p>
    Standard object detectors (like YOLO) only draw bounding boxes around objects. However, for precise height measurement and urban morphology, a simple box is insufficient—the algorithm must identify the exact pixels where the road ends, where the wall touches the ground, and where the roof meets the sky.
</p>
<p>
    To achieve this, the pipeline uses <strong>OneFormer</strong>, a universal transformer-based <strong>Semantic Segmentation</strong> model:
</p>
<ul>
    <li>The model evaluates every individual pixel and assigns it to its true physical surface class.</li>
    <li>While the underlying network can classify 65 urban scene classes, our pipeline extracts and isolates <strong>only the four core structural layers</strong> needed for urban morphology:
        <br>
        <span class="badge badge-bldg">Building Facades</span> (Orange / Yellow) &bull;
        <span class="badge badge-sky">Sky Dome</span> (Sky Blue) &bull;
        <span class="badge badge-road">Road Surface</span> (Slate Purple) &bull;
        <span class="badge badge-sidewalk">Sidewalk / Curb</span> (Soft Green)
    </li>
</ul>

<div class="figure-block">
    <img src="{img_pano_overlay}" alt="360 Scene Segmentation and Building Detection">
    <div class="figure-caption">Figure 2: OneFormer semantic segmentation overlay on the 360° panorama showing isolated buildings, sky, and road layers.</div>
</div>

<p><strong>Key visual elements in Figure 2:</strong></p>
<ul>
    <li><strong>The Gray Horizontal Centerline:</strong> Marks the optical <em>horizon line</em> (the vehicle camera's eye-level elevation).</li>
    <li><strong>The Dark Shaded Region at the Base:</strong> Automatically masks out the survey vehicle's own roof rig so vehicle pixels do not corrupt ground calculations.</li>
    <li><strong>Building Instances:</strong> Individual connected building components are isolated, bounded, and assigned unique IDs (`Bldg #1`, `Bldg #2`, etc.) with their associated detection confidence.</li>
</ul>

<div class="page-break"></div>

<h3>Step 3: How Building Height Is Estimated from a 2D Image</h3>
<p>
    Once the AI has mapped the exact boundaries of a building facade, the pipeline translates flat 2D image coordinates into real-world metric height using <strong>Perspective Geometry</strong> based on three simple physical principles:
</p>

<div class="figure-block">
    <img src="{img_moti_height}" alt="Single Building Detection and Height Estimation">
    <div class="figure-caption">Figure 3: Isolated perspective detection on Moti Towers, predicting a building height of 13.29 m with 96% AI confidence.</div>
</div>

<h4>1. The Fixed Camera Reference (Eye Level & Horizon)</h4>
<p>
    The optical camera is mounted on the survey vehicle at a known fixed height above the roadway surface (standardized at <strong>2.0 metres</strong>). In the calibrated image, the horizontal horizon line represents all points situated at that exact 2.0-metre eye level:
</p>
<ul>
    <li>Everything <strong>below</strong> the horizon line lies closer to the ground than the camera.</li>
    <li>Everything <strong>above</strong> the horizon line rises higher into the air than the camera.</li>
</ul>

<h4>2. Finding Distance from the Building's Base (Ground Contact Point)</h4>
<p>
    On a level road, the base of a building rests on the ground:
</p>
<ul>
    <li>If a building is <strong>very close</strong> to the vehicle, its base appears far below the horizon near the bottom of the image (you have to tilt your head sharply downward to see its foot).</li>
    <li>If a building is <strong>far away</strong> down the street, its base appears higher up in the frame, closely hugging the horizon line.</li>
</ul>
<p>
    By identifying the <strong>bottom edge of the building mask</strong> (where the facade meets the sidewalk/pavement), the algorithm computes the downward viewing angle from the 2-metre camera to the foot of the wall. This angle reveals exactly <strong>how many metres away the building stands</strong>.
</p>

<h4>3. Measuring Upward to the Roofline</h4>
<p>
    With the ground distance established, the pipeline examines the <strong>top edge of the building mask</strong> (where the roofline meets the sky):
</p>
<ul>
    <li>It measures how far above the horizon line the roofline extends (the upward viewing angle).</li>
    <li>Combining <em>how far away the building stands</em> with <em>how high upward the camera must look to see the roof</em>, and adding the camera's baseline 2.0-metre height, yields the total <strong>Estimated Building Height in metres</strong>.</li>
</ul>

<div class="callout">
    <div class="callout-title">&#10004; The Height Formula in Everyday Terms</div>
    <p>
        <strong>Bottom edge of the facade</strong> &rarr; reveals <strong>how far away</strong> the building is standing along the street.<br>
        <strong>Top edge of the facade</strong> &rarr; reveals <strong>how tall</strong> the building rises above the road at that distance.<br>
        In the test case shown in Figure 3 (<em>Moti Towers</em>), OneFormer segmented the facade with <strong>96% confidence</strong> and estimated its height at <strong>13.29 metres</strong>.
    </p>
</div>

<h3>Step 4: Deriving Comprehensive Urban Morphology</h3>
<p>
    The same segmented pixel layers automatically power the remaining urban morphology metrics:
</p>
<ul>
    <li><strong>Sky View Factor (SVF):</strong> Evaluates the upper hemisphere dome to determine how much of the sky is open versus obstructed by buildings and canopy. A value near 1.0 represents wide open space; lower values represent dense street canyons.</li>
    <li><strong>Building Density (%):</strong> The percentage of valid street scene pixels occupied by building structures.</li>
    <li><strong>Street Width & Setback:</strong> Evaluates opposing left-side and right-side building facades to estimate street corridor breadth and distance back from the road curb.</li>
    <li><strong>Street Canyon Ratio (H/W):</strong> The ratio of average building height to street width, defining whether the corridor is open, balanced, or a deep urban canyon.</li>
</ul>

<div class="page-break"></div>

<h2>3. Ground-Truth Verification Using Google Earth Pro</h2>

<div class="figure-block">
    <img src="{img_google_earth}" alt="Google Earth Pro Elevation Verification">
    <div class="figure-caption">Figure 4: Google Earth Pro photorealistic 3D building and street-level elevation interface showing Moti Towers, Perungudi.</div>
</div>

<div class="callout callout-blue">
    <div class="callout-title">&#9432; Ground-Truth Verification Context</div>
    <p>
        To independently validate the accuracy of the camera-derived building height estimation, the detected building facade (<strong>Moti Towers</strong>, located on Rajiv Gandhi Salai, Perungudi, Chennai &mdash; coordinates <code>12&deg;57'46.53" N, 80&deg;14'47.88" E</code>) was cross-referenced in <strong>Google Earth Pro</strong> using its high-resolution photorealistic 3D building model and Street View terrain layers.
    </p>
    <p>
        Reading directly from the Google Earth Pro status bar at the bottom-right corner of the view:
        <br>&bull; <strong>Street / Camera Ground Elevation (<code>eye alt</code>):</strong> <code>21 m</code> above sea level
        <br>&bull; <strong>Building Rooftop Surface Elevation (<code>elev</code>):</strong> <code>34 m</code> above sea level
        <br>&bull; <strong>Ground-Truth Building Height Difference:</strong> &asymp; <strong><code>13 m</code></strong>
        <br>&bull; <strong>Pipeline Automated Estimate:</strong> <strong><code>13.29 m</code></strong> (concurring within ~2% error margin)
    </p>
</div>

<div class="edit-box">
    <h3>Verification Notes & Observations</h3>

    <h4>Test Location & Building Details</h4>
    <div class="edit-placeholder">
        Building: Moti Towers (Commercial / Retail Facade with Trends & ICICI Bank)<br>
        Corridor: Rajiv Gandhi Salai (OMR), Perungudi, Chennai, Tamil Nadu<br>
        GPS Coordinates: 12&deg;57'46.53" N, 80&deg;14'47.88" E
    </div>

    <h4>Google Earth Pro Measurement Procedure</h4>
    <div class="edit-placeholder">
        [Document how the ground level altitude (eye alt) and rooftop cursor elevation (elev) were sampled in Google Earth Pro desktop...]
    </div>

    <h4>Comparison & Accuracy Summary</h4>
    <div class="edit-placeholder">
        [Summarize the comparison metrics, tolerance intervals, and visual alignment between the optical model and Google Earth 3D data...]
    </div>

    <h4>Key Observations & Next Steps</h4>
    <div class="edit-placeholder">
        [Add conclusions, edge cases (e.g. tree occlusions), and upcoming LiDAR point cloud integration notes...]
    </div>
</div>

</body>
</html>
"""

with open(HTML_OUT, "w", encoding="utf-8") as f:
    f.write(html_content)

print(f"HTML generated at: {HTML_OUT} ({len(html_content):,} bytes)")

# Convert HTML to PDF using Microsoft Edge headless
edge_exe = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
if not os.path.exists(edge_exe):
    edge_exe = r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"

cmd = [
    edge_exe,
    "--headless",
    "--disable-gpu",
    "--run-all-compositor-stages-before-draw",
    "--no-pdf-header-footer",
    f"--print-to-pdf={PDF_OUT}",
    HTML_OUT,
]

print("Converting to PDF via headless Microsoft Edge...")
res = subprocess.run(cmd, capture_output=True, text=True)
if os.path.exists(PDF_OUT) and os.path.getsize(PDF_OUT) > 1000:
    print(f"PDF successfully generated: {PDF_OUT} ({os.path.getsize(PDF_OUT):,} bytes)")
else:
    print(f"PDF generation failed or file empty. Return code: {res.returncode}")
    print("Stderr:", res.stderr)
    print("Stdout:", res.stdout)

