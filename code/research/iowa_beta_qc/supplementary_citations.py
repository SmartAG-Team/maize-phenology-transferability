"""Every delivered supplementary display must have a substantive main-text callout."""

import re

def citations(content):
    rows=[]
    for heading,paragraphs in content['sections']:
        for index,text in enumerate(paragraphs):
            for kind,pattern in [('figure',r'\bFig(?:ure)?s?\.?\s+(S\d+(?:\s*[–−-]\s*S?\d+)?[a-z]?)'),
                                 ('table',r'\bTables?\s+(S\d+(?:\s*[–−-]\s*S?\d+)?)')]:
                for match in re.finditer(pattern,text):
                    item=match[1];span=re.search(r'S(\d+)\s*[–−-]\s*S?(\d+)',item)
                    numbers=range(int(span[1]),int(span[2])+1) if span else [int(re.search(r'S(\d+)',item)[1])]
                    for number in numbers:rows.append(dict(kind=kind,display=f'S{number}',section=heading,paragraph=index,citation=match[0],text=text))
    return rows

def verify(main,supplement):
    inventory={('figure','S'+stem[4:]) for stem in supplement['figure_stems']}
    inventory.update(('table',re.match(r'Table\s+(S\d+)\.',t['caption'])[1]) for t in supplement.get('tables',[]))
    main_refs=citations(main);supp_refs=citations(supplement)
    cited={(r['kind'],r['display']) for r in main_refs}
    missing=inventory-cited
    if missing:raise ValueError('Uncited supplementary displays: '+str(sorted(missing)))
    dangling={(r['kind'],r['display']) for r in main_refs+supp_refs}-inventory
    if dangling:raise ValueError('Citation to absent supplementary display: '+str(sorted(dangling)))
    return dict(complete=True,all_supplementary_displays_cited_in_main=True,
        supplementary_figures=sum(kind=='figure' for kind,_ in inventory),supplementary_tables=sum(kind=='table' for kind,_ in inventory),
        main_text_citations=main_refs,supplementary_text_citations=supp_refs,uncited_displays=[],dangling_citations=[])
