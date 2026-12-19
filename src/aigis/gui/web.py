"""Loopback-only optional application, adapted from the existing AIGIS GUI."""
import csv
import io
import json
import threading
import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

from flask import (
    Flask,
    Response,
    jsonify,
    render_template,
    request,
    send_from_directory,
)
from rdkit import Chem
from rdkit.Chem import Draw

from .._prediction_cli import flatten
from .backends import CHEMICAL_MODELS, PRIVATE_MODELS, ChemicalBackend, DemoBackend


def csv_export(result, kind):
    if kind == 'predict':
        rows = [{**r, 'model': result['model'], 'mode': result['mode']} for r in result['results']]
    elif kind == 'compare':
        rows = [{**r, 'model': model, 'mode': p['mode']} for model, p in result.items() for r in p['results']]
    elif kind == 'batch':
        rows = []
        for item in result:
            if 'error' in item:
                rows.append({'id': item['id'], 'error': item['error']})
            else:
                rows.extend({**r, 'id': item['id'], 'model': item['prediction']['model'],
                             'mode': item['prediction']['mode']} for r in item['prediction']['results'])
    else:
        raise ValueError('Network exports use JSON.')
    stream = io.StringIO(newline='')
    fields = ['id', 'mode', 'model', 'rank', 'chembl_target_id', 'uniprot_accession', 'gene_symbol',
              'score', 'supporting_ligand_count', 'maximum_supporting_similarity', 'error']
    writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
    writer.writeheader()
    for row in rows:
        # Prevent molecule identifiers from becoming spreadsheet formulas.
        safe = {k: "'" + v if isinstance(v, str) and v.lstrip().startswith(('=', '+', '-', '@')) else v
                for k, v in row.items()}
        writer.writerow(safe)
    return stream.getvalue()


def workbench_csv(result, kind):
    """Preserve input IDs, the task, and both kinds of supporting evidence."""
    items = result if kind == 'batch' else [{'id': '1', 'prediction': result}]
    rows = []
    for item in items:
        if 'error' in item:
            rows.append({'id': item['id'], 'error': item['error']})
            continue
        data = item['prediction']
        meta = {k: data[k] for k in ('model', 'bundle', 'canonical_smiles', 'requested_targets',
                                    'candidate_count', 'candidate_universe_size', 'closest_joint_similarity',
                                    'weak_penalty', 'integration', 'score_type', 'compact_candidate_count',
                                    'reference_view', 'paired_reference_view',
                                    'same_morgan2_as_reference', 'disconnected_input') if k in data}
        if data.get('integration') == 'fusion':
            meta.update(task=data['task'], parent_smiles=data['parent_smiles'])
        if data.get('integration') == 'expanded':
            meta.update(task=data['task'], parent_smiles=data['parent_smiles'],
                        excluded_accessions=' '.join(data['excluded_accessions']))
        for target in data['results']:
            rows.append({'id': item['id'], **flatten(target), **meta})
    fields = list(dict.fromkeys(key for row in rows for key in row))
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
    writer.writeheader()
    for row in rows:
        writer.writerow({k: "'" + v if isinstance(v, str) and v.lstrip().startswith(('=', '+', '-', '@')) else v
                         for k, v in row.items()})
    return stream.getvalue()


def create_app(*, demo=False, reference=None, backend_factory=None, compact=None, transfer=None,
               general_mode="auto", expanded=None, fusion=None):
    local = bool(compact or transfer or expanded or fusion)
    if local and (demo or reference or backend_factory):
        raise ValueError('Choose one GUI mode at a time.')
    app = Flask(__name__)
    app.config['MAX_CONTENT_LENGTH'] = 2 * 1024 * 1024
    app.json.sort_keys = False
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='aigis-gui')
    lock = threading.Lock()
    jobs = OrderedDict()
    state = {'ready': False, 'message': 'Loading configured resources', 'error': None,
             'mode': 'synthetic demonstration' if demo else 'live chemical inference', 'models': []}
    holder = {}
    if local:
        state['mode'] = 'local prediction'

    def bootstrap():
        try:
            if backend_factory is not None:
                backend = backend_factory()
            elif local:
                from .workbench import WorkbenchBackend
                backend = WorkbenchBackend(compact, transfer, general_mode, expanded=expanded, fusion=fusion)
            elif demo:
                backend = DemoBackend()
            elif reference:
                backend = ChemicalBackend(reference)
            else:
                raise ValueError('Reference required')
            holder['backend'] = backend
            with lock:
                state.update(ready=True, message='Ready', models=backend.models(), resources=backend.resources())
        except Exception:
            app.logger.exception('Configured resource initialization failed')
            unavailable = [{**asdict(m), 'available': False} for m in CHEMICAL_MODELS + PRIVATE_MODELS]
            with lock:
                if local:
                    state.update(error='The model could not load. Check the model directory and installed extras in your terminal.',
                                 message='Resources unavailable', models=[])
                else:
                    state.update(error='Reference unavailable or incompatible. Check your launch configuration, or explicitly restart with --demo.',
                                 message='Resources unavailable', models=unavailable)
    executor.submit(bootstrap)

    @app.before_request
    def local_origin():
        host = request.host.split(':')[0]
        if host not in {'127.0.0.1', 'localhost'}:
            return jsonify(error='Localhost access only'), 403
        origin = request.headers.get('Origin')
        if request.method == 'POST' and (request.headers.get('Sec-Fetch-Site') == 'cross-site' or
                origin and origin not in {'http://' + request.host, 'https://' + request.host}):
            return jsonify(error='Cross-origin requests are disabled'), 403

    @app.after_request
    def headers(response):
        response.headers['X-Content-Type-Options'] = 'nosniff'
        response.headers['Referrer-Policy'] = 'no-referrer'
        response.headers['Content-Security-Policy'] = "default-src 'self'; img-src 'self' blob: data:; style-src 'self'; script-src 'self'; object-src 'none'; base-uri 'self'; frame-ancestors 'none'"
        response.headers['Cache-Control'] = 'no-store'
        return response

    @app.get('/')
    def index():
        return render_template('workbench.html' if local else 'index.html')

    @app.get('/demo/<path:filename>')
    def demo_asset(filename):
        return send_from_directory(Path(__file__).parent / 'demo', filename)

    @app.get('/api/status')
    def status():
        with lock:
            return jsonify(dict(state))

    @app.get('/api/resources')
    def resources():
        with lock:
            return jsonify(models=state['models'], ready=state['ready'], resources=state.get('resources', {}))

    def work(jobid, data, kind):
        with lock:
            jobs[jobid]['status'] = 'running'
        try:
            backend = holder['backend']
            model = data['model']
            k = data['top_k']
            opts = {'exclude': data['exclude']} if data.get('exclude') else {}
            if kind == 'compare':
                result = {m['id']: backend.predict(data['smiles'], m['id'], k)
                          for m in backend.models() if m['available']}
            elif kind == 'network':
                result = backend.network(data['smiles'], model, k)
            elif kind == 'batch':
                result = []
                for item in data['items']:
                    try:
                        result.append({'id': item['id'], 'prediction': backend.predict(item['smiles'], model, k, **opts)})
                    except ValueError:
                        result.append({'id': item['id'], 'error': 'Invalid or unsupported SMILES string.'})
            else:
                result = backend.predict(data['smiles'], model, k, **opts)
            with lock:
                jobs[jobid].update(status='complete', result=result)
        except ValueError as error:
            # Built-in providers use safe explanatory messages, with no local paths.
            with lock:
                jobs[jobid].update(status='failed', error=str(error))
        except Exception:
            app.logger.exception('Prediction request failed')
            with lock:
                jobs[jobid].update(status='failed', error='Prediction failed. Inspect the local server log and configured resources.')

    @app.post('/api/jobs')
    def submit():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify(error='Supply a JSON object'), 400
        kind = data.get('kind', 'predict')
        if kind not in {'predict', 'compare', 'network', 'batch'}:
            return jsonify(error='Unknown operation'), 400
        if local and kind not in ('predict', 'batch'):
            return jsonify(error='Use predict or batch with a local bundle.'), 400
        k = data.get('top_k', 10)
        if local and (type(k) is not int or not 1 <= k <= 2637):
            return jsonify(error='Choose an integer from 1 to 2637.'), 400
        if type(k) is not int or not 1 <= k <= 5000:
            return jsonify(error='Top-K must be an integer between 1 and 5000'), 400
        if not state['ready']:
            return jsonify(error=state['error'] or 'Resources are loading'), 503
        available = [m['id'] for m in state['models'] if m['available']]
        model = data.get('model', available[0])
        if model not in available:
            return jsonify(error='Model unavailable. Supply its compatible provider and trained artifacts separately.'), 422
        if 'exclude' in data:
            omitted = data['exclude']
            if (not local or not isinstance(omitted, list) or len(omitted) > 2637 or
                    any(not isinstance(k, str) or not 0 < len(k.strip()) <= 64 for k in omitted)):
                return jsonify(error='Supply a list of known target identifiers.'), 400
            if omitted:
                predictor = holder['backend'].predictor
                if not predictor.expanded or predictor._resolve(model)[0] is not predictor.expanded:
                    return jsonify(error='Exclusions require an expanded task.'), 400
                try:
                    for identifier in omitted:
                        predictor.expanded._resolve(identifier)
                except ValueError as exc:
                    return jsonify(error=str(exc)), 400
        def valid_smiles_string(x):
            return isinstance(x, str) and 0 < len(x.strip()) <= 4096
        if kind == 'batch':
            items = data.get('items')
            if not isinstance(items, list) or not 1 <= len(items) <= 100:
                return jsonify(error='Supply 1 to 100 batch molecules'), 400
            if any(not isinstance(x, dict) or not valid_smiles_string(x.get('smiles')) or
                   not isinstance(x.get('id', ''), str) or len(x.get('id', '')) > 256 for x in items):
                return jsonify(error='Each batch row needs a SMILES string and an optional string identifier'), 400
            data['items'] = [{'id': x.get('id', str(i + 1)), 'smiles': x['smiles'].strip()} for i, x in enumerate(items)]
        elif not valid_smiles_string(data.get('smiles')):
            return jsonify(error='Supply a nonempty SMILES of at most 4096 characters'), 400
        data.update(model=model, top_k=k)
        with lock:
            if sum(x['status'] in {'running', 'queued'} for x in jobs.values()) >= 4:
                return jsonify(error='Queue full. Wait for a running request.'), 429
            jobid = uuid.uuid4().hex
            jobs[jobid] = {'status': 'queued', 'kind': kind, 'created': time.time()}
            while len(jobs) > 24:
                first = next(iter(jobs))
                if jobs[first]['status'] in {'queued', 'running'}:
                    break
                jobs.pop(first)
        executor.submit(work, jobid, data, kind)
        return jsonify(job=jobid), 202

    @app.get('/api/jobs/<jobid>')
    def job(jobid):
        with lock:
            result = dict(jobs[jobid]) if jobid in jobs else None
        return (jsonify(result), 200) if result else (jsonify(error='Job unavailable'), 404)

    @app.post('/api/probes')
    def select_probes():
        if not expanded or not state['ready']:
            return jsonify(error='Load the expanded bundle to compare kinases.'), 422
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify(error='Supply two candidates and an optional list of available kinases.'), 400
        panel = data.get('panel')
        if panel is not None and (not isinstance(panel, list) or len(panel) > 424):
            return jsonify(error='Provide a list of up to 424 kinase identifiers.'), 400
        try:
            planner = holder['backend'].predictor.expanded
            return jsonify(planner.probes(data.get('first'), data.get('second'), panel=panel))
        except ValueError as exc:
            return jsonify(error=str(exc)), 400

    @app.post('/api/structure')
    def structure():
        data = request.get_json(silent=True)
        smiles = data.get('smiles') if isinstance(data, dict) else None
        if not isinstance(smiles, str) or not 0 < len(smiles) <= 4096:
            return jsonify(error='Supply a valid nonempty SMILES'), 400
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or not mol.GetNumAtoms():
            return jsonify(error='Supply a valid nonempty SMILES'), 400
        drawer = Draw.MolDraw2DSVG(640, 260)
        drawer.DrawMolecule(mol)
        drawer.FinishDrawing()
        return Response(drawer.GetDrawingText(), mimetype='image/svg+xml')

    @app.get('/api/export/<jobid>/<format>')
    def export(jobid, format):
        with lock:
            record = dict(jobs.get(jobid, {}))
        if record.get('status') != 'complete':
            return jsonify(error='No completed result'), 404
        if format == 'json':
            content = json.dumps(record['result'], indent=2, allow_nan=False)
            mimetype = 'application/json'
        elif format == 'csv' and record['kind'] != 'network':
            content = workbench_csv(record['result'], record['kind']) if local else csv_export(record['result'], record['kind'])
            mimetype = 'text/csv'
        else:
            return jsonify(error='Use JSON or CSV; networks support JSON only'), 400
        return Response(content, mimetype=mimetype, headers={
            'Content-Disposition': f'attachment; filename="aigis_{record["kind"]}.{format}"'})

    app.extensions['aigis_gui'] = {'executor': executor, 'holder': holder, 'state': state, 'jobs': jobs}
    return app
