"""Manuscript integration of source-backed SSP climate projections."""

def reference():
    return dict(reference='Thrasher, B., Wang, W., Michaelis, A., Melton, F., Lee, T., Nemani, R., 2022. '
        'NASA Global Daily Downscaled Projections, CMIP6. Scientific Data 9, 262. https://doi.org/10.1038/s41597-022-01393-4',
        citation='Thrasher et al., 2022',
        csl={'id':'thrasher2022_nex_gddp_cmip6','type':'article-journal','title':'NASA Global Daily Downscaled Projections, CMIP6',
             'author':[{'family':f,'given':g} for f,g in [('Thrasher','Bridget'),('Wang','Weile'),('Michaelis','Andrew'),
                       ('Melton','Forrest'),('Lee','Tsengdar'),('Nemani','Ramakrishna')]],
             'issued':{'date-parts':[[2022,6,2]]},'container-title':'Scientific Data','volume':'9','page':'262',
             'DOI':'10.1038/s41597-022-01393-4','URL':'https://www.nature.com/articles/s41597-022-01393-4'},
        claims=['NEX-GDDP-CMIP6 provides daily bias-corrected, statistically downscaled climate projections at 0.25° resolution.'],
        verified_urls=['https://www.nature.com/articles/s41597-022-01393-4',
                       'https://ntrs.nasa.gov/api/citations/20240011616/downloads/s41597-022-01393-4.pdf',
                       'https://developers.google.com/earth-engine/datasets/catalog/NASA_GDDP-CMIP6'])
