================================================================================
                 EXIF COMPENSATION vs MATCH NIR : EXPLICATION
================================================================================

## Pourquoi Match NIR est TRÈS visible vs EXIF compensation est subtile

### Match NIR (Empirique - TRÈS visible)
========================================

Ajuste les valeurs de NIR pour correspondre statistiquement au visible:
  - Cherche : médiane(NIR) = médiane(VIS) et p98(NIR) = p98(VIS)
  - Modifie: exposure + gamma du NIR seul
  - Effet: Changement MAJEUR de luminosité NIR observable visuellement
  - Résultat: Fausse couleur (N,R,G) devient cohérente en luminosité

Exemple: Image sombre
  Avant Match NIR: NIR = très foncé, VIS = normal → déséquilibre visible
  Après Match NIR: NIR = clair, VIS = normal → équilibré, TRÈS visible

### EXIF Compensation (Physique - SUBTILE)
===========================================

Normalise toutes les bandes (VIS et NIR) par leurs facteurs d'exposition:
  - Effet: Multiplie ALL bandes par un ratio : (factor_ref / factor_image)
  - Appliqué à: RGB + NIR ensemble (pas juste NIR)
  - Résultat: Équilibre radiométrique (comparable entre images)
  - Visuel: SUBTILE car proportions RGB/NIR inchangées

Exemple: Image 1 (clair) vs Image 2 (sombre)
  Image 1: ratio = 0.9 (1/0.9 = 1.11× multiplier) → 10% plus clair
  Image 2: ratio = 1.1 (1/1.1 = 0.90× multiplier) → 10% plus foncé
  
  Visuellement: "Oh, c'est légèrement différent" → SUBTILE
  Radiométriquement: Les VRAIES réflectances ρ deviennent comparables

### Workflow optimal : EXIF + Match NIR
========================================

1. EXIF Compensation (Phase 3.2 - actuel):
   - Normalize ALL bandes par exposition
   - Élimine variations temps pose, ISO, f-stop
   - Radiométriquement cohérent
   - Visuellement: légèrement assombrissements/éclaircissements

2. Match NIR (après EXIF):
   - Ajuste proportions NIR vs VIS
   - Affichage équilibré
   - Visuellement: TRÈS evident

Résultat final:
  ✓ Radiométriquement correct (EXIF)
  ✓ Visuellement équilibré (Match NIR)
  ✓ NDVI valide (données linéaires + normalization)

================================================================================
  QUAND VOIT-ON L'EFFET EXIF ?
================================================================================

1. NDVI Comparison (calcul, pas visuel)
   - EXIF-only : NDVI cohérent entre images mêmes sans Match NIR
   - sans EXIF : NDVI incohérent (compare radiation mal normalisée)

2. Zoom sur histogrammes
   - Avec EXIF: pics RGB/NIR décalent légèrement entre images
   - sans EXIF: pics RGB/NIR varient BEAUCOUP plus

3. Mosaïque radiométrique (ODM mapping)
   - Avec EXIF: pas de "seams" (différences entre images)
   - sans EXIF: peut avoir des transition visibles

4. Données d'une cible stable (sol/herbe)
   - Même valeur RGB/NIR extraite de N images
   - Avec EXIF: valeurs proches (1-5% variation)
   - sans EXIF: valeurs très variables (10-30% variation)

================================================================================
  CONFIGURATION OPTIMALE POUR BLASSAC 2022
================================================================================

Recommandation:
  ☑ EXIF Compensation (normalize exposures)
  ☑ Match the NIR to the visible (each image)

Workflow:
  1. Cocher EXIF Compensation
  2. Cocher Match NIR to visible
  3. Valider tout
  4. Résultat: Radiométriquement cohérent + visuellement balancé

Vérification:
  - Calculer NDVI dans QGIS = (NIR - R) / (NIR + R)
  - Vérifier cohérence: même herbe = même NDVI sur toutes images
  - Comparer avec EXIF-only : devrait être similaire mais sans Match NIR subtile

================================================================================
  POUR LA PHASE 3.3 (ARUCO CALIBRATION)
================================================================================

Avec données linéaires + EXIF compensation :
  - On aura ρ (réflectance) comparables entre images
  - ArUco mire (noir/blanc) sera mesurable précisément
  - Calibration K_b (sensibilité) sera plus robuste
  - E_b (éclairement) sera mesurable précisément

Avec juste Match NIR:
  - Empirique, pas de réflectance physique
  - Calibration ArUco moins robuste

=> EXIF Compensation est FONDAMENTAL pour Phase 3.3

================================================================================
  DEBUG: SI EXIF SEMBLE NE RIEN FAIRE
================================================================================

Vérifier:
1. EXIF checkbox coché? 
2. Fichiers EXIF existent? (IRD_0143_1.exif, etc.)
3. Facteurs calcul corrects?
   - Vérifier dans record JSON après write
   - Doit contenir: "exif_compensation": {"enabled": true, "factor": X.XXX}

4. Ratio compensation visibles?
   - SJCam: ratios 1.8-3.0 (66% variation) = 10-200% brightness change
   - Mais appliqué à TOUTES les bandes ensemble = effect dilué
   - Plus facile voir sur histogrammes que visuellement

5. Visuellement subtile = NORMAL
   - Si ca été dramatically different, check EXIF read/compute

================================================================================
