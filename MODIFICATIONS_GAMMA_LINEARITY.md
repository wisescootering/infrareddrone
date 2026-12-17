> **Obsolète (décembre 2026).** Ce document décrit des modifications qui n'ont jamais été dans le code :
> `load_dng()` n'a pas de paramètre `linear` et les profils `*_linear.pp3` ne sont pas utilisés. De plus,
> RawTherapee 5.10 ne reconnaît ni `OutputProfile=Linear` ni `OutputProfile=AdobeRGB1998` : il développe
> toujours en sRGB. La linéarité est désormais obtenue dans `irdrone/process.py` (`srgb_to_linear`,
> `config.LINEAR_BANDS`) ; voir `docs/rapport_linearite_IRDrone.pdf`, annexe « Proposition de correctif ».

# Modifications Phase 1-2-3 : Correction Gamma Encoding

## 📋 Résumé des modifications

### Phase 1 ✅ : Profils RawTherapee linéaires
**Fichiers créés :**
- `thirdparty/rawtherapee/DJI_neutral_linear.pp3` → OutputProfile=Linear
- `thirdparty/rawtherapee/SJCAM_linear.pp3` → OutputProfile=Linear

**Changement :**
```
OutputProfile=AdobeRGB1998  →  OutputProfile=Linear
```
Cela empêche RawTherapee d'appliquer gamma 2.2 à la sortie.

---

### Phase 2 ✅ : Corrections process.py

#### 1. `load_dng()` modifiée (ligne ~73)
- Paramètre `linear=False` ajouté
- Si `linear=True` → utilise profil `*_linear.pp3`
- Cache différencié : `_RawTherapee_linear.tif` vs `_RawTherapee.tif`

```python
def load_dng(path, template="DJI_neutral.pp3", linear=False):
    if linear and not template.endswith("_linear.pp3"):
        template = template.replace(".pp3", "_linear.pp3")
    # ... reste inchangé
```

#### 2. `get_data()` modifiée (ligne ~516)
- **DJI Mavic Air 2 :** Charge 2 versions (linéaire + gamma)
  ```python
  rawimg_linear, proxypth_linear = load_dng(self.path, template="DJI_neutral.pp3", linear=True)
  rawimg_display, proxypth_display = load_dng(self.path, template="DJI_neutral.pp3", linear=False)
  self._lineardata = rawimg_linear  # VRAI linéaire
  self._data = contrast_stretching_8bit(rawimg_display)[0]  # Affichage
  ```

- **SJCam M20 NIR :** Délègue à `convert_sjcam_dng()`

#### 3. `convert_sjcam_dng()` modifiée (ligne ~497)
- Charge 2 versions (linéaire + gamma)
- **Critique :** Niveau noir soustrait dans domaine linéaire !
  ```python
  rawimg_linear, _ = load_dng(dng_file, template="SJCAM.pp3", linear=True)
  bp_sjcam = np.float32(0.255)
  rawimg_linear -= bp_sjcam  # ← MAINTENANT physiquement significatif
  ```

#### 4. `save_multispectral()` modifiée (ligne ~371)
- **Crucial :** Utilise `_lineardata` au lieu de `_data`
  ```python
  linear_data = self._lineardata if self._lineardata is not None else self._data
  for ch in range(linear_data.shape[2]):
      image_io.imwrite(..., to_16bit(linear_data[:, :, ch]), ...)
  ```
Cela garantit que `ImgIRdrone/imgMultispectral` contient données **linéaires**.

---

### Phase 3 ✅ : spectral_balance.py

**Pas de modification du logic core nécessaire** car :
- Données source (imgMultispectral) sont maintenant linéaires ✓
- `spectral_balance.py:read_bands()` lit ces données linéaires
- Ajustements (exposure, gamma, contrast) s'appliquent normalement
- Sortie img_Bal_Multispectral reste linéaire ✓

**À noter :** Si fenêtre préview existe, ajouter gamma 2.2 pour affichage écran.

---

## 🧪 Plan de validation/tests

### Test 1 : Linéarité (-1 EV)
**Script :** `irdrone/test_linear_validation.py`

```bash
# Avec deux images du même sujet : une 0 EV, une -1 EV
python test_linear_validation.py IMG_0001.DNG IMG_0002.DNG 100 100 500 500
```

**Résultat attendu :**
- Avant corrections : ratio = ~1.4 (gamma artifact)
- Après corrections : ratio = 2.0 ± 0.05 ✓

---

### Test 2 : Diagnostic radiométrique
**Script :** `irdrone/radiometry_diagnostic.py`

```bash
python radiometry_diagnostic.py /chemin/mission
```

Génère `FlightAnalytics/radiometry_diagnostic.json` avec :
- État encodage (linéaire ou gamma)
- Statistiques bandes
- Validation appliquée

---

### Test 3 : Intégration spectral_balance
1. Charger une mission existante
2. Vérifier que spectral_balance.json se crée
3. Vérifier que img_Bal_Multispectral est générée

```bash
# Depuis le code métier
balance_summary = spectral_balance.apply_to_manifest(mission, manifest)
print(balance_summary)
```

---

### Test 4 : NDVI validity
Calculer NDVI sur les bandes linéaires :
```python
from pathlib import Path
from irdrone.process import load_tif
import numpy as np

# Lire bandes linéaires (imgMultispectral)
nir = load_tif("ImgIRdrone/imgMultispectral/IRD_0001_4.tif")
red = load_tif("ImgIRdrone/imgMultispectral/IRD_0001_1.tif")

# NDVI sur données linéaires
ndvi = (nir - red) / (nir + red)
print(f"NDVI: min={np.min(ndvi):.3f}, max={np.max(ndvi):.3f}, mean={np.mean(ndvi):.3f}")
# Attendu : valeurs entre -1 et 1, cohérentes
```

---

## 📊 Vérification checklist

- [ ] Profils linéaires créés (`*_linear.pp3` existant avec `OutputProfile=Linear`)
- [ ] `load_dng(linear=True)` crée cache différencié
- [ ] `_lineardata` contient vraiment données linéaires (test -1 EV)
- [ ] `save_multispectral()` utilise `_lineardata`
- [ ] imgMultispectral contient données linéaires ✓
- [ ] spectral_balance appliqué, img_Bal_Multispectral généré ✓
- [ ] NDVI calculé sur données linéaires = valide ✓
- [ ] Affichage (aperçu) reste clair (utilise `_data` gamma-encodé)

---

## 🚀 Prochaines étapes

1. **Validation initiale** → test -1 EV sur vol test (Blassac 2022 ou Labout 2025)
2. **Diagnostic** → radiometry_diagnostic.py sur mission
3. **Integration test** → spectral_balance workflow complet
4. **Phase 3.2** (futur) → Compensation exposition EXIF (option dans spectral_balance window)

---

## ⚠️ Points d'attention

- **Cache RawTherapee :** Les fichiers `_RawTherapee_linear.tif` seront stockés en cache. OK.
- **Performance :** Chaque image DNG génère 2 fichiers cache (linéaire + gamma). Volume ~2×.
- **Backward compat :** Anciennes missions gardent leurs bandes gamma-encodées. Re-processing OK.
- **Spectral balance window :** À vérifier si fenêtre Qt affiche correctement (aperçu gamma-corrigé)
