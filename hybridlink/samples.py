"""Display-only projection for HybridLink schema samples. No dataset or column exceptions."""
import json
import math
import re
from collections import Counter

def classify(value, tokenize, max_tokens):
    if value is None:
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return 'nonfinite'
    if isinstance(value, (bytes, bytearray, memoryview)):
        return 'binary'
    if isinstance(value,str):
        if re.fullmatch(r"""\s*bytearray\(b['"].*['"]\)\s*""",value,re.DOTALL):
            return 'binary'
        text=value
    else:
        try:
            text=json.dumps(value,ensure_ascii=False,allow_nan=False,separators=(',',':'))
        except (ValueError,TypeError):
            return 'invalid'
    if re.search(r'[\ufffd\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ud800-\udfff]',text):
        return 'invalid'
    if len(tokenize(text))>max_tokens:
        return 'long'
    return None

def project(db,tokenize,max_tokens=64):
    counts=Counter()
    tables={}
    for table, rows in db.get('sample_rows',{}).items():
        clean=[]
        for row in rows:
            new={}
            for key,value in row.items():
                reason=classify(value,tokenize,max_tokens)
                if reason: counts[reason]+=1
                new[key]=None if reason else value
            clean.append(new)
        tables[table]=clean
    return dict(db,sample_rows=tables),counts
