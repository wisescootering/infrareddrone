# Guide de Dépannage et Suivi

## 📌 État des modifications (2026-12-01)

### ✅ Complété

| Composant | Modification | Statut | Notes |
|-----------|--------------|--------|-------|
| Profils RawTherapee | Créer DJI_neutral_linear.pp3 et SJCAM_linear.pp3 | ✅ | OutputProfile=Linear |
| process.py load_dng() | Ajouter paramètre linear=False | ✅ | Cache différencié |
| process.py get_data() | Charger 2 versions (linéaire+gamma) | ✅ | DJI + SJCam |
| process.py convert_sjcam_dng() | Soustraire noir en linéaire | ✅ | Physiquement significatif |
| process.py save_multispectral() | Utiliser _lineardata | ✅ | imgMultispectral en linéaire |
| Test linéarité | test_linear_validation.py | ✅ | -1 EV = 2.0× |
| Diagnostic | radiometry_diagnostic.py | ✅ | JSON dans FlightAnalytics |
| Integration test | integration_test.py | ✅ | Flow complet |

### ⏳ À faire (Phase 3.2+)

| Tâche | Description | Priorité | Dépend de |
|-------|-------------|----------|-----------|
| Compensation EXIF | Option "Compensation exposition EXIF" dans fenêtre spectral_balance | Medium | Validation linéarité |
| ArUco calibration | Utiliser mire ArUco ID0 pour calibration radiométrique | Medium | Validation linéarité |
| Mire multispectrale | Support 4-carré blanc/gris pour calibration absolue | Low | Phase 2024+ |

---

## 🐛 Dépannage courant

### Problème 1 : RawTherapee ne reconnaît pas "Linear" comme OutputProfile

**Symptôme :** RawTherapee échoue ou génère TIFF non-linear
**Cause :** Version RawTherapee trop ancienne ou profil mal formé
**Solution :**
```bash
# Vérifier version RawTherapee
rawtherapee --version  # Doit être >= 5.8

# Si "Linear" n'existe pas, essayer sRGB gamma=1.0
# Modifier profil *_linear.pp3:
# OutputProfile=sRGB IEC61966-2.1
```

### Problème 2 : Cache RawTherapee stale

**Symptôme :** Images toujours gamma-encodées même après correction
**Cause :** Fichiers cache `_RawTherapee.tif` ou `_RawTherapee_linear.tif` corrompus
**Solution :**
```bash
# Supprimer tous les caches
find . -name "*_RawTherapee*.tif" -delete

# Re-traiter les images (recréera cache)
python integration_test.py mission_path dng_vis dng_nir
```

### Problème 3 : Test -1 EV échoue (ratio ≠ 2.0)

**Symptôme :** `test_linear_validation.py` retourne ratio < 2.0 (ex: 1.4)
**Cause possible :** 
- Profils linéaires pas utilisés (vérifier template dans load_dng)
- Images source n'ont pas vraiment -1 EV (vérifier EXIF ExposureTime)
- Vignetage ou shading correction trop agressif
**Solution :**
```python
# Désactiver shading_correction pour test pur
from irdrone.process import Image
img = Image("test.DNG", shading_correction=False)
# Si résultat OK sans vignetage → c'est l'artifact vignetage
```

### Problème 4 : imgMultispectral toujours gamma-encodé

**Symptôme :** Après `save_multispectral()`, les TIF ont distribution gamma
**Cause :** `_lineardata` pas initialisé (ancien code)
**Solution :**
```bash
# Vérifier que process.py est bien à jour
grep -n "linear_data = self._lineardata" irdrone/process.py

# Si pas trouvé, re-appliquer le patch save_multispectral()
# Ou déclarer: self._lineardata = raw_data_before_contrast_stretch
```

---

## 🧪 Checklist de validation

### Pour chaque vol traité :

- [ ] DNG VIS et NIR existent
- [ ] `load_dng(linear=True)` crée cache `_RawTherapee_linear.tif`
- [ ] `_lineardata` a valeurs cohérentes (0.0 < mean < 1.0)
- [ ] imgMultispectral créé dans ImgIRdrone/imgMultispectral
- [ ] Chaque bande TIF est en uint16, 16-bits
- [ ] `spectral_balance.py` peut lire les bandes
- [ ] img_Bal_Multispectral générées si balance appliquée

### Test linéarité (-1 EV) :

```bash
# Si images -1 EV disponibles
python irdrone/test_linear_validation.py IMG_0EV.DNG IMG_minus1EV.DNG

# Résultats:
# ✅ OK   : Ratio ≈ 2.0
# ❌ FAIL : Ratio < 2.0 (gamma artifact) ou > 2.0 (error)
```

---

## 📊 Logs à surveiller

### log.txt/console (processing)

**Bon :** 
```
✓ Image exposure 0: (2992, 3992, 3) float32
✓ _lineardata: min=0.0001, max=0.9999, mean=0.3521
Saved linear band red to IRD_0001_1.tif
```

**Mauvais :**
```
_lineardata: min=0.0, max=1.0, mean=0.1203  ← distribution gamma-like
Cannot create cache: _RawTherapee_linear.tif ← profil non trouvé
```

### FlightAnalytics/radiometry_diagnostic.json

**Bon :**
```json
{
  "radiometry": {
    "encoding": "likely_linear",
    "issues": [],
    "recommendations": ["✓ Profils linéaires OK", "✓ _lineardata valide"]
  }
}
```

**Mauvais :**
```json
{
  "radiometry": {
    "encoding": "UNKNOWN",
    "issues": ["Erreur lecture bandes"],
    "recommendations": ["Vérifier imgMultispectral"]
  }
}
```

---

## 🔄 Process de test recommandé

### 1. Test unitaire (rapide, ~2 min)
```bash
cd C:\Documents-Alain\Projet-IRdrone\code_irdrone
python irdrone/test_linear_validation.py IMG_0EV.DNG IMG_minus1EV.DNG 100 100 500 500
```
**Résultat :** ratio = 2.0 ± 0.05 ✓

### 2. Integration test (moyen, ~5 min)
```bash
python integration_test.py ./test_flight VIS_0001.DNG NIR_0001.DNG
# Génère FlightAnalytics/integration_test.json
```
**Résultat :** Tous les steps OK, imgMultispectral créé ✓

### 3. Full workflow test (long, ~30 min)
```bash
# Depuis IRDrone GUI
# Étape 1 → 2 → 3 → 4 → 5 → 6 (spectral_balance)
# Vérifier:
# - ImgIRdrone/imgMultispectral/*.tif créés
# - Spectral balance appliqué (img_Bal_Multispectral)
# - Pas d'erreurs gamma
```

---

## 📝 Notes de suivi

### Session du 2026-12-01

**Travail effectué :**
1. ✅ Diagnostic complet gamma encoding
2. ✅ Création profils linéaires
3. ✅ Modification process.py Phase 1-2
4. ✅ Outils test + diagnostic

**À faire prochainement :**
1. Test sur données réelles (Blassac 2022, Labout 2025 si -1 EV disponible)
2. Validation fenêtre spectral_balance (aperçu)
3. Validation NDVI sur données linéaires
4. Documentation utilisateur

**Points de risque :**
- Cache RawTherapee → solution: script clean-cache
- Performance: 2× fichiers cache → acceptable
- Backward compat: anciennes missions OK (optionnel re-process)

---

## 📞 Contact/Support

Pour questions ou bugs :
- Vérifier d'abord : `MODIFICATIONS_GAMMA_LINEARITY.md`
- Lancer : `radiometry_diagnostic.py`
- Chercher dans : `test_linear_validation.py` logs
- Dernière solution : git diff pour voir toutes modifications
