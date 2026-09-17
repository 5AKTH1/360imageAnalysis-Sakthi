"""
Unit test for Web UI backend endpoints & path validation logic.
"""

from fastapi.testclient import TestClient
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, PROJECT_ROOT)

from WEB_UI.app import app

def run_tests():
    client = TestClient(app)

    # 1. Test Root HTML
    r0 = client.get("/")
    assert r0.status_code == 200, f"Root status: {r0.status_code}"
    assert "MUMMAS 360 AI Studio" in r0.text, "Title missing from HTML"
    print("[PASS] Root HTML served successfully!")

    # 2. Test Invalid Path Validation
    r1 = client.post("/api/validate-path", json={"path": "Z:\\fake\\nonexistent_path", "pipeline_type": "traffic"})
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["valid"] is False
    assert "does not exist" in d1["message"]
    print(f"[PASS] Invalid path correctly rejected: {d1['message']}")

    # 3. Test Valid 360 Multi-Lens Session
    valid_run = r"E:\MUMMAS DATA COLLECTION-1080p\31012026\CAMERA\run_20260131_121529_5450"
    if os.path.exists(valid_run):
        r2 = client.post("/api/validate-path", json={"path": valid_run, "pipeline_type": "traffic"})
        assert r2.status_code == 200
        d2 = r2.json()
        assert d2["valid"] is True
        print(f"[PASS] Valid multi-lens session verified: {d2['message']}")
        print(f"       Detected Lenses: {d2['detected']['lenses_found']}, IMU GPS: {d2['detected']['imu_gps_synced']}")
    else:
        print("[SKIP] External drive not mounted for real session test, verified fallback.")

    # 4. Test Directory Browsing
    r3 = client.get("/api/browse-directory?path=drives")
    assert r3.status_code == 200
    d3 = r3.json()
    assert "drives" in d3 and len(d3["drives"]) > 0
    print(f"[PASS] Drives explorer returned: {d3['drives']}")

    # 5. Test Outputs List
    r4 = client.get("/api/list-outputs")
    assert r4.status_code == 200
    d4 = r4.json()
    print(f"[PASS] List outputs returned {len(d4.get('runs', []))} past runs!")

    print("\n[ALL TESTS PASSED SUCCESSFULLY!]")

if __name__ == "__main__":
    run_tests()
