"""Project scoring rules, shared by both datasets."""
import ast
import math
import re
from decimal import Decimal, InvalidOperation
from src.eval.answer_match import is_abstention
from src.eval.official_score import eval_score, get_clean_string, is_exact_match, anls_compute

TYPES = dict(string='str',str='str',text='str',int='int',integer='int',
             float='float',number='float',list='list',none='none')
INT = re.compile(r'^[+-]?\d+$')
NUM = re.compile(r'^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?$')
GROUP = re.compile(r'^[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?$')


def array(x):
    if isinstance(x, (tuple,list)):
        return list(x),True
    s = str(x).strip()
    if not s:
        return [],False
    if s.startswith('[') and s.endswith(']'):
        try:
            a = ast.literal_eval(s)
            if isinstance(a,list) and all(isinstance(v,(int,str,float)) for v in a):
                return a,True
        except (ValueError,SyntaxError,RecursionError):
            pass
    # Keep a title containing commas intact. The report marks this ambiguity.
    return [x],False


def kind(x):
    s = str(x).strip().lstrip('$').rstrip('%')
    if INT.fullmatch(s) and not (len(s)>1 and s.startswith('0')):
        return 'int'
    if NUM.fullmatch(s) and ('.' in s or 'e' in s.lower()):
        return 'float'
    return 'str'


def scalar(g, p, t):
    if t in ('int','float'):
        a,b = (str(z).strip().lstrip('$').rstrip('%').strip() for z in (g,p))
        if not all(NUM.fullmatch(z) for z in (a,b)):
            return 0.
        try:
            x,y = Decimal(a),Decimal(b)
            if t=='int':
                return float(x==y and x==x.to_integral_value())
            return float(abs(x-y)<=Decimal('0.01')*abs(x))
        except (InvalidOperation,ArithmeticError,ValueError):
            return 0.
    a,b = get_clean_string(g),get_clean_string(p)
    if not a or not b:
        return 0.
    if is_exact_match(a) or re.match(r'^https?://',a) or re.fullmatch(r'\+?[\d ()-]{7,}',a):
        return float(a==b)
    return anls_compute(a,b)


def lists(g,p,soft):
    if not g or not p:
        return float(not g and not p)
    def match(x,y):
        return scalar(x,y,kind(x))
    if soft:
        return (sum(max(match(x,y) for y in p) for x in g)/len(g)
                * math.sqrt(min(1.,len(g)/len(p))))
    if len(g)!=len(p):
        return 0.
    def order(v):
        if kind(v) in ('int','float'):
            return 0,Decimal(str(v).strip().lstrip('$').rstrip('%'))
        return 1,get_clean_string(v)
    return min(match(x,y) for x,y in zip(sorted(g,key=order),sorted(p,key=order)))


def ungroup_number(value):
    """Remove valid thousands separators only in explicitly numeric fields."""
    s = str(value).strip().lstrip('$').rstrip('%').strip()
    return s.replace(',', '') if GROUP.fullmatch(s) else value


def rescore(r,ds):
    gold,pred = r['gold_answer'],r.get('answer','')
    t = TYPES.get(str(r['answer_format']).strip().lower())
    if t is None:
        raise ValueError(f"无法识别答案格式 {r['answer_format']}，请核查题单")
    a = r['is_answerable']
    old = r.get('official_score')
    if old is None:
        try:
            old = eval_score(gold,pred,dict(int='Int',float='Float',str='Str',
                                        list='List',none='None')[t])
        except (ValueError,TypeError,OverflowError):
            old = None
    parsed = r.get('parsed',False) is True
    abstain = is_abstention(pred, r.get('abstain') is True)
    parsed = parsed and (abstain or (pred is not None and str(pred).strip()!=''))
    flags = []
    if r.get('abstain') is False and abstain:
        flags.append('flag_refusal_conflict')
    if r.get('abstain') is True and str(pred).strip().casefold() not in ('','not answerable','无法回答','不可回答'):
        flags.append('flag_answer_conflict')
    original = None
    if not parsed:
        score = strict = None
        outcome = 'parse_failed'
    else:
        if not a or abstain:
            score = strict = float(not a and abstain)
        elif t=='list':
            g,ga = array(gold)
            p,pa = array(pred)
            if not ga:
                flags.append('reference_not_array')
            if not pa:
                flags.append('prediction_not_array')
            strict = lists(g,p,False)
            score = lists(g,p,True)
        else:
            original = strict = score = scalar(gold,pred,t)
            if t in ('int','float'):
                g,p = ungroup_number(gold),ungroup_number(pred)
                if (g,p)!=(gold,pred):
                    flags.append('numeric_separator')
                    strict = score = scalar(g,p,t)
        outcome = ('refuse' if abstain else 'unsupported_answer' if not a else
                   'full' if strict==1 else 'partial' if strict>0 else 'zero')
    return dict(valid=parsed, refused=int(abstain) if parsed else None,
                strict_v1=original if original is not None else strict,
                outcome=outcome, legacy_score=old, list_soft=score, common_strict=strict,
                score_delta=strict-float(old) if score is not None and old is not None else None,
                flags='|'.join(flags))
