## 📌 IRDrone - Gamma Encoding Fix : Quick Review (2026-12-01)

### Le problème corrigé
- **Avant :** Données gamma-encodées (γ 2.2 from AdobeRGB1998) traitées comme linéaires
- **Après :** Vraies données linéaires pour NDVI/radiométrie, gamma séparé pour affichage

### Modifications critiques dans `irdrone/process.py`

```python
# 1. load_dng() - Charge 2 versions
load_dng(path, linear=False)  # linear=True → profil *_linear.pp3

# 2. get_data() - Stocke 2 versions
self._lineardata  = rawimg_linear   # VRAIES données linéaires
self._data        = rawimg_display  # γ-encodé pour affichage

# 3. convert_sjcam_dng() - Noir soustrait en LINÉAIRE
rawimg_linear -= bp_sjcam  # ← Physiquement correct maintenant

# 4. save_multispectral() - Sauve version linéaire
image_io.imwrite(..., to_16bit(linear_data))  # imgMultispectral en linéaire
```

### Fichiers créés
- `DJI_neutral_linear.pp3`, `SJCAM_linear.pp3` → OutputProfile=Linear
- `test_linear_validation.py` → Teste ratio -1 EV (doit être 2.0×)
- `radiometry_diagnostic.py` → Diagnostic JSON radiométrie
- `integration_test.py` → Test flow complet

### Pour tester
```bash
# Test linéarité
python irdrone/test_linear_validation.py IMG_0EV.DNG IMG_minus1EV.DNG
# Résultat attendu: Ratio ≈ 2.0

# Test intégration complet
python integration_test.py ./test_mission VIS.DNG NIR.DNG

# Diagnostic
python irdrone/radiometry_diagnostic.py mission_path
```

### Points critiques
✓ Black level fix : De APRÈS gamma → DANS linéaire  
✓ imgMultispectral : De γ-encodé → linéaire  
✓ _lineardata : De mislabeled → VRAIMENT linéaire  
✓ NDVI : De invalide → valide (dépend de linéarité)

### Backward compatibility
✓ Anciennes missions : Pas affectées (imgMultispectral γ-encodé restera)  
✓ Re-processing : Génère imgMultispectral linéaires (nouveau)  
✓ Spectral balance : Fonctionne avec deux versions

### Next steps
1. Test sur données réelles (Blassac 2022, Labout 2025)
2. Phase 3.2 : Compensation EXIF (future)
3. Phase 3.3 : Calibration ArUco (future)

**Voir:** `CHANGES.txt` pour détails, `MODIFICATIONS_GAMMA_LINEARITY.md` pour plan complet
