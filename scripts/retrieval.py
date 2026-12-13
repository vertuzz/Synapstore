"""Run from repo root after cargo build --release --example retrieval."""
import json, sys, subprocess, re, math
from collections import Counter

def cases(rows):
    for r in rows:
        if 'qa' in r:
            docs = {m['dia_id']:m['speaker']+' '+m['text'] for k,s in r['conversation'].items()
                    if re.fullmatch('session_[0-9]+',k) for m in s}
            qs = [(q['question'],set(q['evidence'])) for q in r['qa'] if q['category']!=5]
        else:
            if r['question_id'].endswith('_abs'): continue
            docs = {k:'\n'.join(m['content'] for m in s) for k,s in zip(r['haystack_session_ids'],r['haystack_sessions'])}
            qs = [(r['question'],set(r['answer_session_ids']))]
        yield docs, [(q,g) for q,g in qs if g and g<=docs.keys()]

def tokens(t):
    return Counter(re.findall(r'\w+',t.lower()))

def run(path):
    totals=Counter()
    n=0
    with subprocess.Popen(['target/release/examples/retrieval'], stdin=-1,stdout=-1,text=True) as proc:
        for docs,qs in cases(json.load(open(path))):
            print(json.dumps([list(docs.items()),[q for q,g in qs]]),file=proc.stdin,flush=True)
            index={i:tokens(t) for i,t in docs.items()}
            freq=Counter(w for c in index.values() for w in c)
            avg=sum(c.total() for c in index.values())/len(index)
            for q,g in qs:
                syn=json.loads(proc.stdout.readline())
                weights={w:math.log((len(index)+1)/(freq[w]+.5)) for w in tokens(q)}
                def score(i):
                    c=index[i]
                    b=.3+.9*c.total()/avg
                    return sum(v*c[w]/(c[w]+b) for w,v in weights.items() if w in c)
                bm=sorted(index,key=score,reverse=True)
                ranks=Counter()
                for seq in [bm,syn]:
                    for j,i in enumerate(seq[:100]): ranks[i]+=1/(61+j)
                for name,ids in [('lexical',syn),('bm25',bm),('rrf',sorted(ranks,key=ranks.get,reverse=True))]:
                    for k in (1,5,10):
                        totals[name+str(k)]+=bool(g.intersection(ids[:k]))
                    totals[name+'All5']+=g.issubset(ids[:5])
                n+=1
                if n%100==0: print(path,n,totals,flush=True)
        proc.stdin.close()
        assert proc.wait()==0
    print(path,n,totals,flush=True)

for path in sys.argv[1:]: run(path)
