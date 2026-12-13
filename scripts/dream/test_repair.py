import sqlite3
import unittest
from dream import PROJECT, safe
from repair import reconcile, undo


class Repairs(unittest.TestCase):
    def test_edit_and_restore(self):
        db=sqlite3.connect(':memory:')
        db.executescript('CREATE TABLE state(key PRIMARY KEY,val);CREATE TABLE turns(role,body);CREATE TABLE dates(id,ts);')
        records={'old':dict(id='old',text='SynapStore backup every two days',source='manual',updated_at=2,tags=['ops']),
                 'new':dict(id='new',text='SynapStore backup daily',source='ops',updated_at=3,tags=['ops'])}
        facts=[dict(subject='SynapStore',predicate='schedule',object='48h',source_chunk='old'),
               dict(subject='test',predicate='standalone',object='ok')]
        def call(name,**args):
            if name=='get_memory': return {'item':records.get(args['id'])}
            if name=='graph_match': return {'facts':facts}
            self.assertEqual(name,'memorize')
            records.pop(args['supersedes'][0])
            key='old' if args['source']=='manual' else 'fixed'
            records[key]=dict(args,id=key,hits=1)
            facts[0].update(object=args['facts'][0][2],source_chunk=key)
            return {'chunk_ids':[key]}
        def infer(*args):
            return [dict(target='old',evidence='new',before='every two days',after='daily at 04',
                         facts=[dict(index=0,object='24h')])]
        records['new']['updated_at']=1
        reconcile(db,call,records,safe,PROJECT,infer)
        self.assertIn('old',records)
        records['new']['updated_at']=3
        reconcile(db,call,records,safe,PROJECT,infer)
        self.assertEqual(facts[0]['object'],'24h')
        self.assertNotIn('old',records)
        records['fixed']['hits']=2
        with self.assertRaises(RuntimeError): undo(db,1,call)
        records['fixed']['hits']=1
        undo(db,1,call)
        self.assertEqual(facts[0]['object'],'48h')
        self.assertEqual(records['old']['source'],'manual')
        db.close()
