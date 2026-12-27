# European Environmental Stratification, version 8

Dataset: Metzger, Marc J. (2018). *The Environmental Stratification of Europe*. University of Edinburgh. https://doi.org/10.7488/ds/2356.

Original repository record: https://datashare.ed.ac.uk/items/fbb099c2-c083-408a-beeb-57e63f0be132/full.

Archive: `EnSv8.zip`, downloaded directly from the original repository on 2026-10-29. Repository MD5 `9eb7338d8ead90b086f2cf1de4507cf8` matches the downloaded file. SHA-256: `40864992e6815cbcb616e93ffe394ac338634614a41ea5856473ce7e4c5cbf96`.

The dataset contains 84 environmental strata (EnS) aggregated into 13 environmental zones (EnZ), with nominal 1-km spatial resolution. The shapefile projection is ETRS89 / LAEA Europe, EPSG:3035. The original shapefile components and version readme are preserved under `EnSv8/EnSv8/`.

License: Creative Commons Attribution 4.0 International Public License, explicitly recorded in `dc.rights` in the preserved `metadata.html`. The separate `depositor_license.txt` contains the repository depositor agreement; it is not the data reuse license.

Classification method: Metzger, M. J., Bunce, R. G. H., Jongman, R. H. G., Mücher, C. A., & Watkins, J. W. (2005). A climatic stratification of the environment of Europe. *Global Ecology and Biogeography*, 14, 549–563. https://doi.org/10.1111/j.1466-822X.2005.00190.x.

The version readme is dated 15 January 2009. Version 8 reprojects and resamples the classification to the EEA 1-km grid, adjusts its coastline to the CORINE/LEAC land mask, and adds Cyprus. This original dataset differs from the later EEA Environmental Zones 2018 derivative, which further extends coverage and adds Arctic and Macaronesia zones. The EEA derivative is not used in this assignment.

The derived mapping is `data/derived/europe_en_zones/reference_cell_en_zones.csv`. Reproduction command from the project root:

```sh
PYTHONPATH=code .venv/bin/python -m research.iowa_stage.en_zones
```

Required packages include pandas, numpy, pyproj, pyshp and shapely. The assignment was executed with shapely 2.2.0; the full versions and file hashes are recorded in the derived `provenance.json`. `pypdf` was used only to extract the preserved text copy of the source PDF; it is not required for point assignment.
