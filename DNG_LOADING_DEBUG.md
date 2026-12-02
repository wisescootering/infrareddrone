# Phase 3.3 DNG Loading Diagnostic

## Problem

Phase 3.3 reports success but TIF quadruplets are empty, NIR band is black.
The root cause: DNG files from SJCam M20 cannot be loaded correctly by rawpy or cv2.

## Solution

Use the diagnostic test to identify EXACTLY which loading method fails:

### Quick Start (Windows)

1. **Double-click this file:**
   ```
   test_dng_loading_debug.bat
   ```

   OR run from terminal:
   ```
   cd C:\Documents-Alain\Projet-IRdrone\code_irdrone
   test_dng_loading_debug.bat
   ```

2. **Read the output carefully.** It will show for the first VIS/NIR pair:

   ```
   Testing FIRST VIS: VIS_0005.dng
   ------ [detailed logs for each loading strategy] ------
   
   Testing FIRST NIR: NIR_0057.dng
   ------ [detailed logs for each loading strategy] ------
   
   SUMMARY
   VIS loaded: True/False
   NIR loaded: True/False
     (If False, shows why)
   ```

## What the Debug Output Means

For each DNG file, you'll see attempts in this order:

### 1. rawpy
```
Attempting rawpy...
  ✓ rawpy OK: shape=(...),  min=..., max=...
                  OR
  rawpy returned invalid data: size=0, max=N/A
                  OR
  rawpy failed: ImportError: No module named 'rawpy'
```

### 2. RawTherapee CLI
```
Attempting RawTherapee CLI...
  Found RawTherapee at: /path/to/rawtherapee  (or "RawTherapee not found in PATH")
  Using profile: SJCAM_linear.pp3 (exists=True/False)
  Running: rawtherapee -c VIS_0005.dng -o /tmp/xxx -p ...
  RawTherapee return code: 0  (0=success, non-zero=failure)
  Generated files: [list of files created]
  TIF files found: 1
  Loading TIF: VIS_0005_linear.tif
  ✓ RawTherapee OK: shape=(...), min=..., max=...
                  OR
  TIF read failed: ...
                  OR
  RawTherapee failed with return code 1
```

### 3. cv2 fallback
```
Attempting cv2.imread fallback...
  ✓ cv2 OK (uint16): shape=(...), min=..., max=...
                  OR
  cv2 returned invalid data: data=None
                  OR
  cv2.imread failed: ...
```

## Expected Results

### GOOD (data loads successfully):
```
NIR loaded: True
  Shape: (5280, 7920), dtype: uint16
  Min: 100, Max: 65000, Mean: 15234.5
```

### BAD (data doesn't load or is empty):
```
NIR loaded: False
  ❌ NIR DATA IS EMPTY OR INVALID - THIS IS THE PROBLEM!
```

## Common Issues & Fixes

| Problem | Cause | Fix |
|---------|-------|-----|
| `rawpy returned invalid data: size=0` | rawpy doesn't support SJCam format | Use RawTherapee |
| `RawTherapee not found in PATH` | RawTherapee not installed | Install RawTherapee or add to PATH |
| `No TIF files generated` | RawTherapee profile path wrong | Check `thirdparty/rawtherapee/*.pp3` exist |
| `cv2 returned None` | cv2 can't read DNG | Need rawpy or RawTherapee |

## Next Steps

After running the test:

1. **If VIS loads but NIR doesn't:**
   - RawTherapee likely can't handle SJCam DNG
   - May need different profile or installation fix

2. **If both load successfully:**
   - Issue is elsewhere (undistortion? TIF creation?)
   - Check create_aruco_quadruplets() logs

3. **If neither loads:**
   - Install RawTherapee or rawpy correctly
   - Add to PATH if needed

## Sharing Results

Please share the full output from the BAT file. It will show:
- Which Python is being used
- Each loading attempt for both VIS and NIR
- Exact error messages
- Final summary

This will let me fix the problem precisely.

---

**Created by Phase 3.3 debugging** - Commit 1b2db03
