import sqlite3
import unittest
from archive import extract
from dream import run, safe


class Review(unittest.TestCase):
    def test_scoped(self):
        for text in ['SynapStore password=123','SynapStore IBAN', 'SynapStore sk-mock', 'unrelated']:
            self.assertFalse(safe(text))
        self.assertEqual(extract('agy',dict(type='USER_INPUT',content='<USER_REQUEST>a</USER_REQUEST>b')),('user','a'))
        self.assertIsNone(extract('codex',dict(type='tool'))[0])

    def test_checkpoint(self):
        db=sqlite3.connect(':memory:')
        db.executescript('CREATE TABLE state(key PRIMARY KEY,val);CREATE TABLE turns(session,role,body);')
        db.execute("INSERT INTO turns VALUES ('codex','user','SynapStore has no LLM')")
        def call(name,**args):
            self.assertEqual(name,'changes_since')
            return dict(cursor=5,items=[])
        def infer(items):
            return [dict(text='SynapStore has no LLM',kind='decision',sources=[key])
                    for key in [next(iter(items)),'bogus']]
        with self.assertRaises(RuntimeError):
            run(db,lambda items: (_ for _ in ()).throw(RuntimeError()),call)
        self.assertEqual(list(db.execute('select * from state')),[])
        run(db,infer,call)
        run(db,None,call)
        self.assertEqual(db.execute('SELECT count(*) FROM proposals').fetchone()[0],1)
        db.close()


if __name__=='__main__': unittest.main()
