"""Public GUI boundaries, real chemical adapter and synthetic-mode separation."""
import csv
import io
import tempfile
import threading
import time
import unittest
from pathlib import Path
from fixtures import make_reference
from aigis import ChemicalPredictor
from aigis.gui.backends import DemoBackend
from aigis.gui.web import create_app


class GUITests(unittest.TestCase):
    def setUp(self):
        self.apps = []

    def tearDown(self):
        for app in self.apps:
            state = app.extensions['aigis_gui']
            if 'backend' in state['holder']:
                state['executor'].submit(state['holder']['backend'].close).result(timeout=20)
            state['executor'].shutdown(wait=True)

    def client(self, **kwargs):
        app = create_app(**kwargs); self.apps.append(app); client = app.test_client()
        deadline = time.monotonic()+20
        while time.monotonic() < deadline:
            state = client.get('/api/status').get_json()
            if state['ready'] or state['error']: return client
            time.sleep(.01)
        self.fail('Startup timed out')

    def result(self, client, payload):
        response = client.post('/api/jobs',json=payload)
        self.assertEqual(response.status_code,202,response.get_json())
        job = response.get_json()['job']
        for _ in range(1000):
            record = client.get('/api/jobs/'+job).get_json()
            if record['status'] in {'complete','failed'}: return job,record
            time.sleep(.01)
        self.fail('Job timed out')

    def test_explicit_demo_and_private_unavailability(self):
        client = self.client(demo=True)
        self.assertIn(b'Prediction workspace',client.get('/').data)
        examples = client.get('/demo/examples.json').get_json()['examples']
        for example in examples:
            _,record = self.result(client,{'smiles':example['smiles'],'model':'demo_integrated','top_k':3})
            self.assertTrue(record['result']['synthetic'])
            self.assertEqual(len(record['result']['results']),3)
        response=client.post('/api/jobs',json={'smiles':examples[0]['smiles'],'model':'model_d'})
        self.assertEqual(response.status_code,422)
        _,record=self.result(client,{'smiles':'CCO','model':'demo_chemical'})
        self.assertEqual(record['status'],'failed')
        self.assertIn('listed examples',record['error'])

    def test_missing_reference_never_becomes_demo(self):
        client=self.client(reference='does-not-exist')
        status=client.get('/api/status').get_json()
        self.assertFalse(status['ready'])
        self.assertTrue(all(not x['available'] for x in status['models']))
        self.assertEqual(client.post('/api/jobs',json={'smiles':'CCO'}).status_code,503)

    def test_structure_errors_and_host_origin_guards(self):
        client=self.client(demo=True)
        self.assertEqual(client.post('/api/structure',json={'smiles':'CCO'}).status_code,200)
        for payload in [{'smiles':'not-a-molecule'},{'smiles':''},[],{'smiles':4}]:
            self.assertEqual(client.post('/api/structure',json=payload).status_code,400)
        self.assertEqual(client.get('/api/status',headers={'Host':'evil.example'}).status_code,403)
        self.assertEqual(client.post('/api/structure',json={'smiles':'CCO'},headers={'Origin':'https://evil.example'}).status_code,403)
        self.assertEqual(client.post('/api/structure',json={'smiles':'CCO'},headers={'Sec-Fetch-Site':'cross-site'}).status_code,403)
        self.assertIn("frame-ancestors 'none'",client.get('/').headers['Content-Security-Policy'])

    def test_invalid_request_limits(self):
        client=self.client(demo=True)
        for payload in [[],{'kind':'unknown'}, {'top_k':True},{'top_k':0},{'top_k':1.5},
                        {'top_k':5001},{'smiles':'x'*4097},{'kind':'batch','items':[]},
                        {'kind':'batch','items':[{'smiles':'CCO'}]*101},
                        {'kind':'batch','items':[{'smiles':'CCO','id':4}]}]:
            self.assertEqual(client.post('/api/jobs',json=payload).status_code,400,payload)

    def test_batch_exports_and_demo_graph(self):
        client=self.client(demo=True)
        smiles=client.get('/demo/examples.json').get_json()['examples'][0]['smiles']
        job,record=self.result(client,{'kind':'batch','model':'demo_chemical','items':[
            {'id':'=HYPERLINK("bad")','smiles':smiles},{'id':'invalid','smiles':'CCO'}]})
        self.assertEqual(record['status'],'complete')
        self.assertIn('error',record['result'][1])
        exported=client.get('/api/export/'+job+'/csv')
        parsed=list(csv.DictReader(io.StringIO(exported.data.decode())))
        self.assertTrue(parsed[0]['id'].startswith("'="))
        self.assertEqual(client.get('/api/export/'+job+'/json').status_code,200)
        self.assertEqual(client.get('/api/export/'+job+'/exe').status_code,400)
        _,graph=self.result(client,{'kind':'network','model':'demo_chemical','smiles':smiles})
        self.assertTrue(graph['result']['synthetic'])
        self.assertEqual(len(graph['result']['edges']),9)
        _,comparison=self.result(client,{'kind':'compare','smiles':smiles})
        self.assertEqual(set(comparison['result']),{'demo_chemical','demo_integrated'})

    def test_real_chemical_matches_existing_engine(self):
        with tempfile.TemporaryDirectory() as temporary:
            reference=make_reference(Path(temporary)/'reference')
            client=self.client(reference=reference)
            for model in ['moltarpred_refined','moltarpred_max','aigis_default','maccs_anchor']:
                with ChemicalPredictor(reference,configuration=model) as predictor:
                    expected=predictor.predict('CCOC',top_k=3)
                _,record=self.result(client,{'smiles':'CCOC','model':model,'top_k':3})
                self.assertEqual(record['status'],'complete')
                output=record['result']
                self.assertFalse(output['synthetic'])
                self.assertEqual([r['uniprot_accession'] for r in output['results']],[r.uniprot_accession for r in expected])
                self.assertEqual([r['score'] for r in output['results']],[r.chemical_evidence_score for r in expected])
            _,graph=self.result(client,{'kind':'network','smiles':'CCOC'})
            self.assertEqual(graph['result']['edges'],[])
            self.assertFalse(graph['result']['synthetic'])
            _,invalid=self.result(client,{'smiles':'invalid-smiles'})
            self.assertEqual(invalid['status'],'failed')
            # Close the worker's SQLite reference before Windows removes the fixture.
            state=self.apps[-1].extensions['aigis_gui']
            state['executor'].submit(state['holder'].pop('backend').close).result()

    def test_queue_limits_and_single_owner_thread(self):
        release=threading.Event(); owner=[]
        class BlockingDemo(DemoBackend):
            def __init__(self): super().__init__();owner.append(threading.get_ident())
            def predict(self,*args):
                assert threading.get_ident()==owner[0]
                release.wait(5)
                return super().predict(*args)
        client=self.client(backend_factory=BlockingDemo)
        smiles=client.get('/demo/examples.json').get_json()['examples'][0]['smiles']
        try:
            for _ in range(4):self.assertEqual(client.post('/api/jobs',json={'smiles':smiles}).status_code,202)
            self.assertEqual(client.post('/api/jobs',json={'smiles':smiles}).status_code,429)
        finally:release.set()


if __name__=='__main__':unittest.main()
