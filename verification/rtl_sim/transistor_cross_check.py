"""Boolean cell-model checks, retained under the historical filename.

This file does not read a transistor netlist, a layout, or a technology model.
It cannot establish DRC, LVS, leakage, dynamic hazards, or physical reliability.
Actual RTL is checked separately by tools/track2.py rtl.
"""
from itertools import product


def run_transistor_checks():
    checks=0
    for a,b in product((-1,0,1),repeat=2):
        ap,an=int(a==1),int(a==-1)
        bp,bn=int(b==1),int(b==-1)
        cp,cn=ap & bp,an & bn
        sp=((ap ^ bp) & (1 ^ (an | bn))) | cn
        sn=((an ^ bn) & (1 ^ (ap | bp))) | cp
        pp,pn=(ap & bp)|(an & bn),(ap & bn)|(an & bp)
        assert not (sp & sn or cp & cn or pp & pn)
        assert (sp-sn)+3*(cp-cn)==a+b
        assert pp-pn==a*b
        checks+=1
    result={'status':'pass','qualification':'boolean_model_only','input_pairs':checks,
            'physical_drc':'not_run','physical_lvs':'not_run','leakage':'not_measured'}
    print(result)
    return result


if __name__=='__main__':run_transistor_checks()
