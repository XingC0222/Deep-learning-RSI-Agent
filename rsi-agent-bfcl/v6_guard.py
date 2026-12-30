"""Human-engineered execution guards; never learned claims or oracle dispatch.

Identifier shape is only a reason to DEFER to the ordinary agent, not evidence
that an identifier or route is valid. Both local arms share feedback validation.
"""
import json
import re
from v4_env import decode
from v4_skill import compile_program

# Public API conventions, not instance mappings or private benchmark answers.
LOOKUPS={
    'get_nearest_airport_by_city':('location','nearest_airport',r'[A-Z]{3}',{'Unknown',''}),
    'get_zipcode_based_on_city':('city','zipcode',r'[0-9]{5}',{'00000',''}),
}


def applicability(program,case):
    try:program=compile_program(program,case)
    except ValueError as e:return False,'invalid_program: '+str(e)
    for node in program['steps']:
        spec=LOOKUPS.get(node['tool'])
        if spec is None:continue
        arg,field,pattern,sentinels=spec
        ref=node['args'].get(arg,'')
        if not ref.startswith('input.'):continue
        value=case['input'].get(ref.split('.',1)[1])
        if isinstance(value,str) and re.fullmatch(pattern,value):
            return False,'identifier_shaped_input: '+ref+' must not be blindly converted by this program'
    return True,'no_identifier_shape_conflict'


def checked_feedback(tool,text):
    """Preserve actual return and mark unusable lookup results as errors."""
    spec=LOOKUPS.get(tool)
    if spec is None:return text,None
    value=decode(text)
    if not isinstance(value,dict) or 'error' in value:return text,None
    field=spec[1]
    resolved=value.get(field)
    if not isinstance(resolved,str) or resolved in spec[3] or not re.fullmatch(spec[2],resolved):
        issue='invalid_lookup_identifier'
        return json.dumps({'error':issue,'executed':True,'actual_return':value,'raw_feedback':text,
            'instruction':'Do not pass an unresolved placeholder to the target. '
              'Retain original inputs and reconsider within the remaining budget.'},ensure_ascii=False),issue
    return text,None
