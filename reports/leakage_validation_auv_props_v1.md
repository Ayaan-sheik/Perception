# Leakage validation — datasets/auv_props_v1

- Image counts: {'train': 8836, 'val': 1259, 'test': 1554}
- Corrupt images: 0
- Missing labels: 0
- Invalid annotation lines: 0
- Exact duplicates: PASS (0 cross-split)
- Near duplicates (phash<=6): FAIL (890 cross-split pairs)
- Cross-video/source-group leakage: PASS (0 groups)
- Synthetic provenance leakage: FAIL (1 violations)
  - synthetic set 'bins_torpedo_v1' (400 images in train): manifest declares crop_source_split=None, background_source_split=None — NOT train-only, this is leakage
- Class counts per split: {'train': {'gate': 2673, 'buoy': 19719, 'bins': 270, 'torpedo_board': 262}, 'val': {'gate': 34, 'buoy': 2971, 'bins': 8, 'torpedo_board': 101}, 'test': {'gate': 228, 'buoy': 4640, 'bins': 14, 'torpedo_board': 30}}
- Result: FAIL
