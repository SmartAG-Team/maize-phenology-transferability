# European environmental-zone assignment

`reference_cell_en_zones.csv` contains one row for each of the 4,283 reference weather cells. The existing five-class MAT `zone` column is retained. `en_zone`, `en_zone_id` and `en_zone_name` identify the published EnZ classification; `en_stratum` identifies the finer EnS classification. This is a geographical post-hoc stratification of existing predictions, with no model refitting.

All 4,283 weather-cell centers are assigned to ten of the thirteen published environmental zones. Exact polygon coverage assigns 4,282 centers. Coastal cell `1886_353` (54.7° N, 8.6° E) lies 282.1155 m outside the source land boundary and is assigned to the nearest zone, Atlantic North (`ATN`), and its nearest stratum `ATN4`. This cell supplies 47 DWD observations in 14 planting sequences (1981–1997).

Distances use the source EPSG:3035 projection after transforming coordinates from EPSG:4326 with `always_xy=True`. Direct coverage remains the first rule. Valid uncovered centers use the nearest zone polygon and the nearest finer stratum within that zone; ties use the original integer zone/stratum identifier. `en_zone_original_status`, `en_zone_assignment` and `en_zone_distance_m` preserve the original no-coverage flag, assignment method and distance. Missing coordinates remain unassigned rather than receiving a geographic classification.

The original shapefiles include 12 invalid zone geometries and 77 invalid stratum geometries, primarily self-contacting rings. `shapely.make_valid` is applied and documented in `geometry_audit.json`; the largest absolute area difference is 0.00855 m² for zones and 0.000641 m² for strata. Every weather-cell membership was compared against the original unmodified geometries and zero differences occurred. Original source files remain unchanged.

`coverage.csv` reports coverage and zone sample sizes. `zone_catalog.csv` preserves all thirteen published zone identifiers. `geometry_audit.json` records geometry validity and processing. `provenance.json` records dataset/source/license, software versions, checksums, assignment method and input hash.

Programmatic interface:

```python
from research.iowa_stage.en_zones import assign_en_zones, prepare

# A dataframe needs weather_cell, weather_latitude and weather_longitude.
mapping, geometry_audit = assign_en_zones(reference_cells)

# Or read the standard reference cells and write the reproducible derived files.
mapping = prepare()
```

Validation covers exact preservation of the input cell count and MAT zones, unique weather-cell keys, complete EnZ/EnS agreement, explicit missing-coordinate status and audited nearest-polygon coastal assignment, and identical reference-cell memberships before and after geometry validation.
