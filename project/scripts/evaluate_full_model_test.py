"""Evaluate the frozen deployed model on the existing official-test subset.

Writes a new versioned result directory; never refits or overwrites older scores.
"""
import sys, json, csv, time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from sklearn.neighbors import BallTree
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from predictor import GeoPredictor, _sha
from experiment_utils import read_csv, geographic_errors, metrics
DEST = ROOT / 'results/full_model_test_v1'


def main():
    DEST.mkdir(exist_ok=True)
    if (DEST / 'metrics.json').exists():
        raise FileExistsError('Preserve completed evaluation; use saved results.')
    manifest = ROOT / 'results/final_test_v1/test_manifest.csv'
    embedding = ROOT / 'data/embeddings/test_streetclip.npy'
    extraction = json.loads((ROOT / 'results/final_test_v1/extraction.json').read_text())
    predictor = GeoPredictor('full_expansion_v1', device='cpu')
    rows = read_csv(manifest)
    assert len(rows) == 1816
    assert [r['id'] for r in rows] == [r['id'] for r in read_csv(ROOT / 'data/embeddings/test_streetclip_ids.csv')]
    assert _sha(embedding) == extraction['embedding_sha256']
    assert extraction['encoder_revision'] == predictor.revision
    assert _sha(manifest) == extraction['test_manifest_sha256']
    protocol = dict(model='full_expansion_v1', model_sha256=predictor.model_sha256,
                    training_references=len(predictor.references), test_images=len(rows),
                    test_manifest_sha256=_sha(manifest), embedding_sha256=_sha(embedding),
                    encoder_revision=predictor.revision, lambda_=predictor.strength, k=predictor.k,
                    bootstrap_repetitions=1000, bootstrap_seed=20261216,
                    comparison='Frozen latest soft model versus original hard-gate model on identical 1816 queries.',
                    test_history='Official test previously scored for original hard-gate model; selected test photos used in live demos. Not a pristine untouched test. No test-driven fitting or tuning in this evaluation.',
                    policy='No refitting, hyperparameter selection, exclusions by error, or model changes after scoring.')
    declared = DEST / 'protocol.json'
    if declared.exists():
        existing = json.loads(declared.read_text())
        assert all(existing[k] == v for k, v in protocol.items())
    else:
        declared.write_text(json.dumps(dict(declared_utc=datetime.now(timezone.utc).isoformat(), **protocol), indent=2)+'\n')
    # Reproduce all saved development coordinates through the deployed predictor first.
    validation = np.load(ROOT / 'results/full_expansion_v1/validation_predictions.npz')
    pilot = np.load(ROOT / 'data/embeddings/pilot_streetclip.npy', mmap_mode='r')
    check = predictor.predict_embeddings(pilot[validation['validation_pilot_rows']])
    assert np.allclose([[p['latitude'], p['longitude']] for p in check], validation['predicted_latlon'], rtol=0, atol=1e-10)
    print('All 2000 development predictions reproduced.', flush=True)
    ids = {r['id'] for r in rows}
    assert not ids.intersection(r['id'] for r in predictor.references)
    assert not {r['sequence'] for r in rows}.intersection(r['sequence'] for r in predictor.references)
    truth = np.array([[float(r['latitude']), float(r['longitude'])] for r in rows])
    minimum = BallTree(np.radians(predictor.latlon), metric='haversine').query(np.radians(truth), k=1)[0][:, 0] * 6371.0088
    assert minimum.min() >= 1
    start = time.perf_counter()
    prediction = predictor.predict_embeddings(np.load(embedding))
    elapsed = time.perf_counter() - start
    coords = np.array([[p['latitude'], p['longitude']] for p in prediction])
    errors = geographic_errors(truth, coords)
    # Independent spherical-law calculation checks every per-image error.
    a, b = np.radians(truth), np.radians(coords)
    independent = 6371.0088*np.arccos(np.clip(np.sin(a[:,0])*np.sin(b[:,0])+np.cos(a[:,0])*np.cos(b[:,0])*np.cos(a[:,1]-b[:,1]), -1, 1))
    assert np.allclose(errors, independent, atol=1e-6, rtol=0)
    old = [r for r in read_csv(ROOT / 'results/final_test_v1/predictions.csv') if r['method'] == 'locked_hybrid']
    assert [r['id'] for r in old] == [r['id'] for r in rows]
    old_errors = np.array([float(r['error_km']) for r in old])
    old_metrics = json.loads((ROOT / 'results/final_test_v1/metrics.json').read_text())['scores']['locked_hybrid']
    for key, value in metrics(old_errors).items():
        assert np.isclose(value, old_metrics[key])
    scores = metrics(errors)
    groups = {}
    for i, row in enumerate(rows): groups.setdefault(row['sequence'], []).append(i)
    arrays = [np.array(v) for v in groups.values()]
    rng = np.random.default_rng(protocol['bootstrap_seed'])
    keys = ['median_km', 'mean_km', 'within_25_km', 'within_50_km', 'within_100_km']
    samples, differences = {k: [] for k in keys}, {k: [] for k in keys}
    for _ in range(protocol['bootstrap_repetitions']):
        ix = np.concatenate([arrays[i] for i in rng.integers(len(arrays), size=len(arrays))])
        latest, earlier = metrics(errors[ix]), metrics(old_errors[ix])
        for k in keys:
            samples[k].append(latest[k]); differences[k].append(latest[k]-earlier[k])
    intervals = {k: np.percentile(v, [2.5, 97.5]).tolist() for k,v in samples.items()}
    paired = {k: dict(latest_minus_original=scores[k]-old_metrics[k], bootstrap_95_percent_interval=np.percentile(differences[k], [2.5,97.5]).tolist()) for k in keys}
    fields = ['id','region','sequence','true_latitude','true_longitude','pred_latitude','pred_longitude','error_km','selected_training_id','minimum_training_gap_km']
    with (DEST / 'predictions.csv').open('w', newline='') as f:
        writer=csv.DictWriter(f, fieldnames=fields);writer.writeheader()
        for i,row in enumerate(rows):
            writer.writerow(dict(id=row['id'],region=row['region'],sequence=row['sequence'],true_latitude=truth[i,0],true_longitude=truth[i,1],pred_latitude=coords[i,0],pred_longitude=coords[i,1],error_km=errors[i],selected_training_id=prediction[i]['selected_reference_id'],minimum_training_gap_km=minimum[i]))
    regions=np.array([r['region'] for r in rows])
    report=dict(scored_utc=datetime.now(timezone.utc).isoformat(), model=protocol['model'], model_sha256=predictor.model_sha256,
                protocol_sha256=_sha(declared), test_manifest_sha256=_sha(manifest), embedding_sha256=_sha(embedding),
                training_references=len(predictor.references), test_images=len(rows), test_capture_sequences=len(groups),
                scores=scores, original_hard_gate_scores=old_metrics, sequence_group_bootstrap_95_percent_intervals=intervals,
                paired_latest_minus_original=paired, regional_scores={r:metrics(errors[regions==r]) for r in sorted(set(regions))},
                cached_feature_inference_seconds=elapsed, timing_note='Classification, retrieval and medoid only; cached pinned encoder features. Excludes image encoding, loading, metrics and bootstrap.',
                predictions_sha256=_sha(DEST/'predictions.csv'), caveats=[protocol['test_history'],'Uneven regional coverage; sequence bootstrap does not cover all spatial dependence.','External StreetCLIP pretraining overlap remains unknown.','Reference coverage changes along with model formulation versus original model; not a controlled single-component ablation.'])
    assert _sha(ROOT/'data/models/full_expansion_v1.joblib')==predictor.model_sha256
    (DEST/'metrics.json').write_text(json.dumps(report,indent=2)+'\n')
    (DEST/'verification.json').write_text(json.dumps(dict(passed=True, development_predictions_reproduced=2000, all_test_errors_independently_checked=1816, shared_training_ids=0, shared_training_sequences=0, minimum_training_gap_km=float(minimum.min()), frozen_model_hash_unchanged=True, original_test_artifacts_preserved=True),indent=2)+'\n')
    print(json.dumps(scores,indent=2),flush=True)
    print('Paired median change:',json.dumps(paired['median_km']),flush=True)


if __name__ == '__main__': main()
