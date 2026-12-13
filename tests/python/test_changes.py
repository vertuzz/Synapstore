from test_mcp import McpClient
import tempfile
import unittest
from pathlib import Path


class Journal(unittest.TestCase):
    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            client = McpClient(Path(d)/'db')
            self.addCleanup(client.close)
            def call(tool, **kw):
                error, data = client.tool(tool, **kw)
                self.assertFalse(error, data)
                return data
            result = call('apply_batch', items=[{'text':x,'timestamp_ms':1}
                                                for x in ('blue car','red car')])
            a,b = [x['chunk_ids'][0] for x in result['results']]
            page = call('list_memories',limit=1)
            last = call('list_memories',after=page['next'])
            self.assertEqual({x['id'] for x in page['items']+last['items']},{a,b})
            self.assertIsNone(last['next'])
            self.assertEqual(call('find_similar',id=a)['hits'][0]['id'],b)
            first = call('changes_since',limit=1)
            self.assertTrue(first['more'])
            self.assertEqual(call('changes_since',cursor=first['cursor'])['items'][0]['id'],b)
            self.assertTrue(client.tool('apply_batch',items=[{'text':'valid'}, {'text':''}])[0])
            self.assertTrue(client.tool('merge_memories',text='one',supersedes=[a,a])[0])
            self.assertEqual(len(call('changes_since')['items']),2)
            c = call('merge_memories',text='two cars',supersedes=[a,b])['chunk_ids'][0]
            self.assertIn(a,call('get_memory',id=c)['item']['source'])
            self.assertIsNone(call('get_memory',id=a)['item'])
            self.assertEqual([x['deleted'] for x in call('history',id=a)['items']],[False,True])
            self.assertEqual(call('find_similar',id=c)['hits'],[])
            self.assertIn('calls',call('usage_report'))
