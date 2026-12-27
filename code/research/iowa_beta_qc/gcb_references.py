"""Verified additions for the GCB revision; the existing bibliography is preserved.

Claims are deliberately narrower than the manuscript's study-specific operators.
In particular, interval projection and the choice of bootstrap weather-cell units
are study definitions, not methods attributed to these sources.
"""

from copy import deepcopy

ADDITIONAL_REFERENCES = [
    {
        "reference": (
            "Willmott, C.J., Ackleson, S.G., Davis, R.E., Feddema, J.J., Klink, K.M., "
            "Legates, D.R., O'Donnell, J., Rowe, C.M., 1985. Statistics for the evaluation "
            "and comparison of models. Journal of Geophysical Research 90(C5), "
            "8995–9005. https://doi.org/10.1029/JC090iC05p08995"
        ),
        "citation": "Willmott et al., 1985",
        "csl": {
            "id": "willmott1985_model_evaluation",
            "type": "article-journal",
            "title": "Statistics for the evaluation and comparison of models",
            "author": [
                {"family": "Willmott", "given": "Cort J."},
                {"family": "Ackleson", "given": "Steven G."},
                {"family": "Davis", "given": "Robert E."},
                {"family": "Feddema", "given": "Johannes J."},
                {"family": "Klink", "given": "Katherine M."},
                {"family": "Legates", "given": "David R."},
                {"family": "O'Donnell", "given": "James"},
                {"family": "Rowe", "given": "Clinton M."},
            ],
            "issued": {"date-parts": [[1985, 9, 20]]},
            "container-title": "Journal of Geophysical Research",
            "volume": "90",
            "issue": "C5",
            "page": "8995-9005",
            "publisher": "American Geophysical Union",
            "DOI": "10.1029/JC090iC05p08995",
            "URL": "https://agupubs.onlinelibrary.wiley.com/doi/10.1029/JC090iC05p08995",
        },
        "claims": [
            "Page 8996 defines the model-minus-observation difference d_j = p_j - o_j (Eq. 1).",
            "Page 8996 defines weighted mean absolute error (Eqs. 2a–b), reducing to the usual arithmetic MAE for equal weights.",
            "Pages 8997–8999 discuss bootstrap confidence intervals for model-evaluation statistics.",
        ],
        "verified_urls": [
            "https://agupubs.onlinelibrary.wiley.com/doi/10.1029/JC090iC05p08995",
            "https://weather.unl.edu/~crowe/pubs/Willmott_etal_JGR_1985.pdf",
        ],
    },
    {
        "reference": (
            "Fox, D.G., 1981. Judging air quality model performance: A summary of the "
            "AMS workshop on dispersion model performance, Woods Hole, Mass., "
            "8–11 September 1980. Bulletin of the American Meteorological Society "
            "62(5), 599–609. https://doi.org/10.1175/1520-0477(1981)062<0599:JAQMP>2.0.CO;2"
        ),
        "citation": "Fox, 1981",
        "csl": {
            "id": "fox1981_model_bias",
            "type": "article-journal",
            "title": (
                "Judging Air Quality Model Performance: A Summary of the AMS "
                "Workshop on Dispersion Model Performance, Woods Hole, Mass., "
                "8–11 September 1980"
            ),
            "author": [{"family": "Fox", "given": "Douglas G."}],
            "issued": {"date-parts": [[1981, 5, 1]]},
            "container-title": "Bulletin of the American Meteorological Society",
            "volume": "62",
            "issue": "5",
            "page": "599-609",
            "publisher": "American Meteorological Society",
            "DOI": "10.1175/1520-0477(1981)062<0599:JAQMP>2.0.CO;2",
            "URL": "https://journals.ametsoc.org/abstract/journals/bams/62/5/1520-0477_1981_062_0599_jaqmp_2_0_co_2.xml",
        },
        "claims": [
            "The publisher abstract explicitly identifies bias as the average of observed–predicted differences, complementary to error variability.",
            "The sign convention in this study is explicitly prediction minus observation; the source is cited for the mean-difference concept, not its algebraic sign.",
        ],
        "verified_urls": [
            "https://journals.ametsoc.org/abstract/journals/bams/62/5/1520-0477_1981_062_0599_jaqmp_2_0_co_2.xml",
            "https://nepis.epa.gov/Exe/ZyPURL.cgi?Dockey=9100FE6M.TXT",
        ],
    },
    {
        "reference": (
            "Field, C.A., Welsh, A.H., 2007. Bootstrapping clustered data. Journal of the "
            "Royal Statistical Society: Series B (Statistical Methodology) 69(3), "
            "369–390. https://doi.org/10.1111/j.1467-9868.2007.00593.x"
        ),
        "citation": "Field and Welsh, 2007",
        "csl": {
            "id": "field2007_cluster_bootstrap",
            "type": "article-journal",
            "title": "Bootstrapping clustered data",
            "author": [
                {"family": "Field", "given": "C. A."},
                {"family": "Welsh", "given": "A. H."},
            ],
            "issued": {"date-parts": [[2007]]},
            "container-title": "Journal of the Royal Statistical Society: Series B (Statistical Methodology)",
            "volume": "69",
            "issue": "3",
            "page": "369-390",
            "publisher": "Royal Statistical Society",
            "DOI": "10.1111/j.1467-9868.2007.00593.x",
            "URL": "https://academic.oup.com/jrsssb/article-abstract/69/3/369/7109361",
        },
        "claims": [
            "Bootstrap procedures for clustered data must account for the dependence structure and the underlying data model.",
            "The cluster bootstrap resamples complete clusters; observations within a selected cluster remain together.",
        ],
        "verified_urls": [
            "https://rss.onlinelibrary.wiley.com/doi/abs/10.1111/j.1467-9868.2007.00593.x",
            "https://academic.oup.com/jrsssb/article-abstract/69/3/369/7109361",
            "https://bemlar.ism.ac.jp/zhuang/Refs/Refs/field2007jrssb.pdf",
        ],
    },
    {
        "reference": (
            "Tao, F., Zhang, S., Zhang, Z., Rötter, R.P., 2014. Maize growing duration "
            "was prolonged across China in the past three decades under the combined "
            "effects of temperature, agronomic management, and cultivar shift. Global "
            "Change Biology 20(12), 3686–3699. https://doi.org/10.1111/gcb.12684"
        ),
        "citation": "Tao et al., 2014",
        "csl": {
            "id": "tao2014_maize_phenology_management",
            "type": "article-journal",
            "title": (
                "Maize growing duration was prolonged across China in the past three "
                "decades under the combined effects of temperature, agronomic "
                "management, and cultivar shift"
            ),
            "author": [
                {"family": "Tao", "given": "Fulu"},
                {"family": "Zhang", "given": "Shuai"},
                {"family": "Zhang", "given": "Zhao"},
                {"family": "Rötter", "given": "Reimund P."},
            ],
            "issued": {"date-parts": [[2014]]},
            "container-title": "Global Change Biology",
            "volume": "20",
            "issue": "12",
            "page": "3686-3699",
            "publisher": "Wiley",
            "DOI": "10.1111/gcb.12684",
            "URL": "https://onlinelibrary.wiley.com/doi/10.1111/gcb.12684",
        },
        "claims": [
            "Observed maize phenology reflects temperature, sowing-date management and cultivar changes rather than temperature alone.",
            "At Chinese stations during 1981–2009, cultivar changes could counteract temperature-associated shortening of the growing period.",
        ],
        "verified_urls": [
            "https://onlinelibrary.wiley.com/doi/10.1111/gcb.12684",
        ],
    },
    {
        "reference": (
            "Kusmec, A., Schnable, P.S., 2024. Phenological adaptation is insufficient "
            "to offset climate change-induced yield losses in US hybrid maize. Global "
            "Change Biology 30(10), e17539. https://doi.org/10.1111/gcb.17539"
        ),
        "citation": "Kusmec and Schnable, 2024",
        "csl": {
            "id": "kusmec2024_phenological_adaptation",
            "type": "article-journal",
            "title": (
                "Phenological Adaptation Is Insufficient to Offset Climate "
                "Change-Induced Yield Losses in US Hybrid Maize"
            ),
            "author": [
                {"family": "Kusmec", "given": "Aaron"},
                {"family": "Schnable", "given": "Patrick S."},
            ],
            "issued": {"date-parts": [[2024, 10, 21]]},
            "container-title": "Global Change Biology",
            "volume": "30",
            "issue": "10",
            "page": "e17539",
            "publisher": "Wiley",
            "DOI": "10.1111/gcb.17539",
            "URL": "https://onlinelibrary.wiley.com/doi/10.1111/gcb.17539",
        },
        "claims": [
            "Historical US maize phenological trends were not uniformly stable; the trend in planting dates reversed around 2005.",
            "Projected benefits of phenological adaptation depend on assumptions about management, crop responses and heat stress.",
        ],
        "verified_urls": [
            "https://onlinelibrary.wiley.com/doi/10.1111/gcb.17539",
            "https://onlinelibrary.wiley.com/doi/pdfdirect/10.1111/gcb.17539",
        ],
    },
    {
        "reference": (
            "Yin, X., Kropff, M.J., McLaren, G., Visperas, R.M., 1995. A nonlinear "
            "model for crop development as a function of temperature. Agricultural "
            "and Forest Meteorology 77(1–2), 1–16. "
            "https://doi.org/10.1016/0168-1923(95)02236-Q"
        ),
        "citation": "Yin et al., 1995",
        "csl": {
            "id": "yin1995_beta_temperature",
            "type": "article-journal",
            "title": "A nonlinear model for crop development as a function of temperature",
            "author": [
                {"family": "Yin", "given": "Xinyou"},
                {"family": "Kropff", "given": "Martin J."},
                {"family": "McLaren", "given": "Graham"},
                {"family": "Visperas", "given": "Romeo M."},
            ],
            "issued": {"date-parts": [[1995, 11]]},
            "container-title": "Agricultural and Forest Meteorology",
            "volume": "77",
            "issue": "1-2",
            "page": "1-16",
            "publisher": "Elsevier",
            "DOI": "10.1016/0168-1923(95)02236-Q",
            "URL": "https://www.sciencedirect.com/science/article/pii/016819239502236Q",
        },
        "claims": [
            "Page 4, Eqs. 3 and 5 define the beta temperature response and its optimum in terms of the two endpoint exponents.",
            "Page 12, Eq. 8b gives the cardinal-temperature parameterization with a remaining curvature exponent beta; its note added in proof identifies the optimum development rate R0.",
            "The study's dimensionless response sets R0 to one and denotes the original exponent beta by kappa; this is a normalization and reparameterization of Eq. 8b.",
        ],
        "verified_urls": [
            "https://www.sciencedirect.com/science/article/pii/016819239502236Q",
            "https://research.wur.nl/en/publications/a-nonlinear-model-for-crop-development-as-a-function-of-temperatu/",
            "https://edepot.wur.nl/215405",
        ],
    },
]

def additional_references():
    """Return independent records suitable for appending to a preserved bibliography."""
    from .discussion_references import references
    return deepcopy(ADDITIONAL_REFERENCES) + references()
