"""Optional BM25 and rank fusion for small personal stores. No disk cache."""
import argparse
import re
import sqlite3
from collections import Counter
from dream import rpc


def ranked(query, hybrid=False, call=rpc):
    words = re.findall(r'\w+',query)
    if not words: return []
    db = sqlite3.connect(':memory:')
    db.execute('CREATE VIRTUAL TABLE docs USING fts5(id UNINDEXED,body)')
    args = {'limit':100}
    docs = {}
    while True:
        page = call('list_memories',**args)
        for item in page['items']:
            docs[item['id']] = item['text']
        if not page['next']: break
        args['after'] = page['next']
    db.executemany('INSERT INTO docs VALUES (?,?)',docs.items())
    terms = ' OR '.join('"'+w+'"' for w in words)
    sequences = [[r[0] for r in db.execute('SELECT id FROM docs WHERE docs MATCH ? ORDER BY rank LIMIT 100',(terms,))]]
    db.close()
    if hybrid:
        sequences.append([r['id'] for r in call('recall',query=query,top_k=100)['hits']])
    scores = Counter()
    for seq in sequences:
        for i,k in enumerate(seq):
            if k in docs: scores[k]+=1/(61+i)
    return [(k,docs[k]) for k,_ in scores.most_common(10)]


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hybrid',action='store_true',help='also query the configured remote embedder')
    parser.add_argument('query')
    args=parser.parse_args()
    for key,text in ranked(args.query,args.hybrid): print(key,text)
