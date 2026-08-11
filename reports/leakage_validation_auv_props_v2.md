# Leakage validation — datasets/auv_props_v2

- Image counts: {'train': 8836, 'val': 1259, 'test': 1554}
- Corrupt images: 0
- Missing labels: 0
- Invalid annotation lines: 0
- Exact duplicates: PASS (0 cross-split)
- Near duplicates (phash<=6): FAIL (716 cross-split pairs)
- Cross-video/source-group leakage: PASS (0 groups)
- Synthetic provenance leakage: PASS (0 violations)
- Class counts per split: {'train': {'gate': 2673, 'buoy': 19719, 'bins': 0, 'torpedo_board': 531}, 'val': {'gate': 34, 'buoy': 2971, 'bins': 8, 'torpedo_board': 101}, 'test': {'gate': 228, 'buoy': 4640, 'bins': 14, 'torpedo_board': 30}}
- Result: FAIL
