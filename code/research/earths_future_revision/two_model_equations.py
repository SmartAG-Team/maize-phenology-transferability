"""Native editable mathematics for the approved two-model supplementary profile.

Each expression mirrors two_model_content._equations. No legacy source-number
remapping is used: S3 is residual correction, S6 calibration weights, S7 the
assessment operator and S8 symmetric exposure-error attribution.
"""
from publication.equations import run,elem,sub,frac,hat,summation,delimiter
from publication.numbered_equations import word_equation


def _arr(*rows):
    return elem('eqArr',*[elem('e',*row) for row in rows])


def _s(name,index):
    return sub(run(name),index)


def _both(value,index,power):
    return elem('sSubSup',elem('e',value),elem('sub',run(index)),elem('sup',run(power)))


def _arrival(index,power=None):
    return _both(hat(run('t')),index,power) if power else sub(hat(run('t')),index)


def _loss(s,d):
    return [run('L('),_s('s',str(s)),run(','),_s('d',str(d)),run(')')]


def expression(number):
    """Return fresh OMML nodes, so expressions can be inserted in many files."""
    number=str(number)
    if number=='S1':
        return [run('MAT = '),frac([run('1')],[run('30')]),summation('a=1981','2010',[
            frac([run('1')],[_s('N','a')]),summation('q=1','Nₐ',[
                frac([_s('T','min,a,q'),run(' + '),_s('T','max,a,q')],[run('2')])])])]
    if number=='S2':
        return [_arr(
            [run('r(T) = T − 8  (8 ≤ T ≤ 30),     r(T) = '),
             frac([run('22(44 − T)')],[run('14')]),run('  (30 < T < 44)')],
            [run('r(T) = 0  otherwise,     C(d) = '),summation('q=0','d',[run('r('),_s('T','q'),run(')')]),run(',   C(−1) = 0')],
            [_s('d','h'),run(' = min'),delimiter([run('d ∈ {0, …, H − 1}: C(d) ≥ '),_s('θ','h')],'{','}')],
            [_arrival('h','T'),run(' = max'),delimiter([run('0, '),_s('d','h'),run(' − 1 + '),
                frac([_s('θ','h'),run(' − C('),_s('d','h'),run(' − 1)')],
                    [run('max[C('),_s('d','h'),run(') − C('),_s('d','h'),run(' − 1), '),_s('ε','r'),run(']')])],'[',']')],
            [_arrival('h','fit'),run(' = '),_arrival('h','T'),run('  (crossing found)')],
            [_arrival('h','fit'),run(' = H − 1 + '),frac([_s('θ','h'),run(' − C(H − 1)')],
                [run('max[C(H − 1)/H, '),_s('ε','tail'),run(']')]),run('  (otherwise)')])]
    if number=='S3':
        return [_arr(
            [_s('z','i,h'),run(' = '),frac([_s('x','i,h'),run(' − μ')],[_s('σ','x')]),
             run(',     '),_s('δ','i,h'),run(' = '),_s('f','ψ'),run('('),_s('z','i,h'),run(')')],
            [_arrival('i,h','M'),run(' = '),_s('max','1≤g≤h'),run(' max'),
             delimiter([run('0, '),_arrival('i,g','T'),run(' + '),_s('δ','i,g')],'[',']')])]
    if number=='S4':
        return [_arr(
            [run('ℒ = '),frac([run('1')],[run('10 days',True)]),summation('i','',[
                _s('w','i'),delimiter([_arrival('i,hᵢ'),run(' − '),_s('t','i')],'|','|')])],
            [run(' − λ '),summation('j','',[_s('v','j'),run(' log max',True),delimiter([
                summation('k=ℓⱼ','uⱼ',[_s('p','k'),run('('),_s('d','j'),run(')')]),run(', ε')],'[',']')]),run(' + ℛ')])]
    if number=='S5':
        return [_arr(
            [_s('τ','h'),run(' = '),_s('max','1≤g≤h'),_arrival('g'),run(',     '),_s('a','h'),
             run('(d) = σ'),delimiter([frac([run('d − '),_s('τ','h')],[_s('s','day')])])],
            [_s('p̃','0'),run(' = 1 − '),_s('a','1'),run(',   '),_s('p̃','k'),run(' = '),
             _s('a','k'),run(' − '),_s('a','k+1'),run(' (1 ≤ k < 17),   '),_s('p̃','17'),run(' = '),_s('a','17')],
            [_s('p','k'),run('(d) = '),frac([run('max'),delimiter([_s('p̃','k'),run('(d), ε')],'[',']')],
                [summation('b=0','17',[run('max'),delimiter([_s('p̃','b'),run('(d), ε')],'[',']')])])])]
    if number=='S6':
        rows=[]
        for record,source,category,location,year in [('i','D','hᵢ','ℓᵢ','aᵢ'),('j','V','cⱼ','ℓⱼ','aⱼ')]:
            name='w' if record=='i' else 'v'
            rows.append([_s(name,record),run(' = '),frac([run('1')],[
                _s('K',source),run(' '),_s('S',f'{source},{category}'),
                _s('Y',f'{source},{location},{category}'),_s('N',f'{source},{location},{year},{category}')]),
                run(',     '),summation(record,'',[_s(name,record)]),run(' = 1')])
        return [_arr(*rows)]
    if number=='S7':
        return [sub(hat(run('u')),'i'),run(' = min'),delimiter([run('max'),delimiter([
            _s('d','i'),run(', '),_arrival('i,hᵢ')]),run(', '),_s('U','i')],'[',']'),
            run(',     '),_s('e','i'),run(' = '),sub(hat(run('u')),'i'),run(' − '),_s('d','i')]
    if number=='S8':
        return [_arr(
            [run('L(s,d) = '),delimiter([_s('E','τ'),run('(s,s+d) − '),_s('E','recorded')],'|','|')],
            [_s('A','s'),run(' = '),frac([
                delimiter([*_loss(0,0),run(' − '),*_loss(1,0)],'[',']'),run(' + '),
                delimiter([*_loss(0,1),run(' − '),*_loss(1,1)],'[',']')],[run('2')])],
            [_s('A','d'),run(' = '),frac([
                delimiter([*_loss(0,0),run(' − '),*_loss(0,1)],'[',']'),run(' + '),
                delimiter([*_loss(1,0),run(' − '),*_loss(1,1)],'[',']')],[run('2')])],
            [_s('A','s'),run(' + '),_s('A','d'),run(' = '),*_loss(0,0),run(' − '),*_loss(1,1)])]
    raise ValueError('Unknown two-model supplementary equation: '+number)


def write_equation(document,number):
    word_equation(document,str(number),expression(number))
    document.paragraphs[-1].paragraph_format.keep_with_next=True
