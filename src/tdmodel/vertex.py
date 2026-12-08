"""Vertex registry backend for custom batch workers, using trusted skops artifacts in GCS.

No managed prediction endpoint is assumed. Serialize registry writes in orchestration.
"""
import json
import tempfile
from pathlib import Path
from uuid import uuid4

import fsspec
import skops.io
from google.cloud import aiplatform

from tdmodel.drift import build_profile
from tdmodel.metrics import evaluate
from tdmodel.registry import Champion


def setup(cfg):
    r = cfg['registry']
    aiplatform.init(project=r['project'], location=r['region'])
    return r


def model_id(r):
    return f"projects/{r['project']}/locations/{r['region']}/models/{r['model_id']}"


def load(cfg, alias='champion', version=None):
    r = setup(cfg)
    m = aiplatform.Model(model_name=model_id(r), version=version or alias)
    root = m.gca_resource.artifact_uri
    with fsspec.open(root + '/metadata.json', 'rt') as f:
        meta = json.load(f)
    with fsspec.open(root + '/model.skops', 'rb') as f:
        pipe = skops.io.loads(f.read(), trusted=['sklearn.tree._tree.Tree'])
    return Champion(pipe, cfg['model_name'], alias, str(m.version_id), '',
                    meta['threshold'], meta['profile'])


def register(cfg, pipe, X, y, va, threshold, val, test, checks, sha):
    from google.api_core.exceptions import NotFound

    r = setup(cfg)
    parent = model_id(r)
    try:
        aiplatform.Model(model_name=parent)
    except NotFound:
        parent = None
    previous = None
    if parent:
        try:
            previous = load(cfg)
        except NotFound:
            pass
    if previous:
        old = evaluate(y.iloc[va], previous.model.predict_proba(X.iloc[va])[:, 1],
                       previous.threshold)
        checks['champion_comparison'] = val['roc_auc'] >= (
            old['roc_auc'] + cfg['gates'].get('min_auc_gain', 0.0))
    passed = all(checks.values())
    root = r['artifact_root'].rstrip('/') + '/' + uuid4().hex
    meta = {'threshold': threshold, 'profile': build_profile(X.iloc[va],
            pipe.predict_proba(X.iloc[va])[:, 1], cfg), 'val': val, 'test': test,
            'checks': checks, 'git_sha': sha}
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / 'model.skops'
        skops.io.dump(pipe, path)
        with fsspec.open(root + '/model.skops', 'wb') as f:
            f.write(path.read_bytes())
    with fsspec.open(root + '/metadata.json', 'wt') as f:
        json.dump(meta, f)
    kwargs = {'parent_model': parent} if parent else {'model_id': r['model_id']}
    m = aiplatform.Model.upload(display_name=cfg['model_name'], artifact_uri=root,
        serving_container_image_uri=r['serving_image'], version_aliases=['candidate'],
        is_default_version=not parent, **kwargs)
    # Registry only: the configured container is not used by custom batch workers.
    if passed and r.get('auto_promote', False):
        if previous:
            aiplatform.models.ModelRegistry(model_id(r)).add_version_aliases(['previous'], version=previous.version)
        aiplatform.models.ModelRegistry(model_id(r)).add_version_aliases(['champion'], version=m.version_id)
    return {'version': str(m.version_id), 'gates_passed': passed,
            'promoted_to_champion': passed and r.get('auto_promote', False),
            'gate_checks': checks, 'val': val, 'test': test}


def rollback(cfg):
    r = setup(cfg)
    previous = load(cfg, 'previous')
    aiplatform.models.ModelRegistry(model_id(r)).add_version_aliases(['champion'], version=previous.version)
    return previous.version


def promote_version(cfg, version):
    from google.api_core.exceptions import NotFound

    r = setup(cfg)
    m = aiplatform.Model(model_name=model_id(r), version=version)
    with fsspec.open(m.gca_resource.artifact_uri + '/metadata.json', 'rt') as f:
        meta = json.load(f)
    if not all(meta['checks'].values()):
        raise ValueError('Candidate failed gates')
    candidate = load(cfg, 'candidate')
    if candidate.version != str(version):
        raise ValueError('Candidate is stale')
    registry = aiplatform.models.ModelRegistry(model_id(r))
    try:
        previous = load(cfg)
    except NotFound:
        previous = None
    if previous and previous.version != str(version):
        registry.add_version_aliases(['previous'], version=previous.version)
    registry.add_version_aliases(['champion'], version=version)
