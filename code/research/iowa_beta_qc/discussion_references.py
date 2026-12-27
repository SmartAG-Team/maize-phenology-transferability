"""Primary AFM evidence for response calibration and weather-resolution interpretation."""

from copy import deepcopy

def _record(key, title, authors, year, volume, page, doi, pii, reference, claims, extra_urls=()):
    url = 'https://www.sciencedirect.com/science/article/pii/' + pii
    return dict(reference=reference, citation=authors[0][0] + ' et al., ' + str(year),
        csl=dict(id=key, type='article-journal', title=title,
            author=[dict(family=family, given=given) for family, given in authors],
            issued={'date-parts': [[year]]}, **{'container-title': 'Agricultural and Forest Meteorology'},
            volume=volume, page=page, publisher='Elsevier', DOI=doi, URL=url),
        claims=claims, verified_urls=[url, 'https://doi.org/' + doi, *extra_urls])

RECORDS = [
    _record('tan2024_phenological_clustering',
        'Overcoming mechanistic limitations of process-based phenological models: A data clustering method for large-scale applications',
        [('Tan', 'Jiaojiao'), ('Zhao', 'Gang'), ('Tian', 'Qi'), ('Zheng', 'Lei'),
            ('Kang', 'Xiaofeng'), ('He', 'Qinsi'), ('Shi', 'Yu'), ('Chen', 'Bin'),
            ('Wu', 'Dingrong'), ('Yao', 'Ning'), ('He', 'Liang'), ('Srivastava', 'Amit Kumar'),
            ('Li', 'Yi'), ('He', 'Jianqiang'), ('Feng', 'Hao'), ('Yu', 'Qiang')],
        2024, '356', '110167', '10.1016/j.agrformet.2024.110167', 'S0168192324002806',
        'Tan, J., Zhao, G., Tian, Q., Zheng, L., Kang, X., He, Q., Shi, Y., Chen, B., Wu, D., '
        'Yao, N., He, L., Srivastava, A.K., Li, Y., He, J., Feng, H., Yu, Q., 2024. '
        'Overcoming mechanistic limitations of process-based phenological models: A data clustering '
        'method for large-scale applications. Agricultural and Forest Meteorology 356, 110167. '
        'https://doi.org/10.1016/j.agrformet.2024.110167',
        ['Abstract and Sections 2–4: twelve models, 27 years and 46 sites for one rice cultivar, Shanyou63.',
            'Thermal requirements varied across environments despite a common cultivar; environmental clustering improved prediction.',
            'Three-segment piecewise-linear formulations outperformed beta-response variants in this rice comparison.',
            'The present maize study uses overall calibration; it does not evaluate or reproduce the clustering method.'],
        ['https://papers.agrivy.com/webfiles/papers/2024-AFM-110167.pdf']),
    _record('zhao2015_multiscale_weather',
        'Demand for multi-scale weather data for regional crop modeling',
        [('Zhao', 'Gang'), ('Siebert', 'Stefan'), ('Enders', 'Andreas'),
            ('Eyshi Rezaei', 'Ehsan'), ('Yan', 'Changqing'), ('Ewert', 'Frank')],
        2015, '200', '156-171', '10.1016/j.agrformet.2014.09.026', 'S0168192314002500',
        'Zhao, G., Siebert, S., Enders, A., Eyshi Rezaei, E., Yan, C., Ewert, F., 2015. '
        'Demand for multi-scale weather data for regional crop modeling. Agricultural and Forest '
        'Meteorology 200, 156–171. https://doi.org/10.1016/j.agrformet.2014.09.026',
        ['Publisher volume 200, 15 January 2015, pages 156–171; the 2014 DOI component is not the journal publication year.',
            'Regional winter-wheat yield simulations compared 1-km forcing with weather aggregated to 10–100 km.',
            'Aggregation effects differed with spatial heterogeneity and terrain; resolution requirements depend on production setting, output and model.',
            'This is evidence about spatial weather resolution, not seven-day temporal tokenization or a demonstrated cause of current maize errors.'],
        ['https://www.lap.uni-bonn.de/de/forschung/projekte/multiscale-modelling-of-extreme-events']),
    _record('kang2024_maize_phenology',
        'Performance of nine maize phenology models in China under historical climate change conditions',
        [('Kang', 'Xiaofeng'), ('Wu', 'Dingrong'), ('Tan', 'Jiaojiao'), ('Wang', 'Peijuan'),
            ('Ma', 'Yuping'), ('Yang', 'Jianying'), ('Wang', 'Chunyi'), ('Huo', 'Zhiguo'),
            ('Tian', 'Qi'), ('Yu', 'Qiang')],
        2024, '358', '110234', '10.1016/j.agrformet.2024.110234', 'S0168192324003472',
        'Kang, X., Wu, D., Tan, J., Wang, P., Ma, Y., Yang, J., Wang, C., Huo, Z., Tian, Q., '
        'Yu, Q., 2024. Performance of nine maize phenology models in China under historical climate '
        'change conditions. Agricultural and Forest Meteorology 358, 110234. '
        'https://doi.org/10.1016/j.agrformet.2024.110234',
        ['Publisher abstract: nine models evaluated using 150 Chinese sites over 1981–2021.',
            'Models assigning relatively high development rates just above base temperature tended to have lower reproductive-period RMSE.',
            'Nonconstant thermal/photothermal-requirement models had less temperature-related systematic bias.',
            'These results support a qualitative comparison, not validation of the current curvature or direct comparison of RMSE with MAE.']),
]

def references():
    from .discussion_literature import references as expanded_references
    return deepcopy(RECORDS) + expanded_references()
