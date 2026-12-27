"""Native editable Office Math, with centered expressions and end numbers."""

from docx.oxml import OxmlElement

from docx.oxml.ns import qn

def elem(tag,*children):
    node=OxmlElement('m:'+tag)
    for child in children:node.append(child)
    return node

def run(text,upright=False):
    node=elem('r')
    if upright:
        style=elem('sty');style.set(qn('m:val'),'p');node.append(elem('rPr',style))
    value=elem('t');value.text=text;node.append(value);return node

def sub(value,index):return elem('sSub',elem('e',value),elem('sub',run(index)))

def sup(value,index):return elem('sSup',elem('e',value),elem('sup',run(index)))

def frac(top,bottom):return elem('f',elem('num',*top),elem('den',*bottom))

def hat(value):
    mark=elem('chr');mark.set(qn('m:val'),'̂')
    return elem('acc',elem('accPr',mark),elem('e',value))

def summation(lower,upper,content):
    char=elem('chr');char.set(qn('m:val'),'∑');location=elem('limLoc');location.set(qn('m:val'),'undOvr')
    return elem('nary',elem('naryPr',char,location),elem('sub',run(lower)),elem('sup',run(upper)),elem('e',*content))

def delimiter(content,left='(',right=')'):
    before=elem('begChr');before.set(qn('m:val'),left);after=elem('endChr');after.set(qn('m:val'),right)
    return elem('d',elem('dPr',before,after),elem('e',*content))
