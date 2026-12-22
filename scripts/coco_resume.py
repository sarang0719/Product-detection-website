"""Save deterministic batches of model results so evaluation can resume."""
import hashlib
import json


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.part')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def evaluation_key(rows, files):
    digest = hashlib.sha256(b'vinvl-evaluation-v1')
    digest.update(json.dumps(rows, sort_keys=True).encode())
    for file in files:
        with file.open('rb') as handle:
            digest.update(hashlib.file_digest(handle, 'sha256').digest())
    return digest.hexdigest()


def run_batches(rows, key, progress_path, evaluate_batch, batch_size=16):
    ids = [row['id'] for row in rows]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError('Evaluation requires a nonempty split with unique image IDs')
    progress = {'key': key, 'correct': 0, 'total': 0, 'predictions': []}
    if progress_path.exists():
        saved = json.loads(progress_path.read_text())
        if saved['key'] == key:
            progress = saved
    predictions = progress['predictions']
    completed = len(predictions)
    if [row['image_id'] for row in predictions] != ids[:completed]:
        raise ValueError('Saved predictions do not match the evaluation split')
    for start in range(completed, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        correct, total, captions = evaluate_batch(batch)
        if len(captions) != len(batch) or not 0 <= correct <= total or not total:
            raise ValueError('Invalid evaluation batch')
        progress['correct'] += correct
        progress['total'] += total
        predictions.extend({'image_id': row['id'], 'caption': caption}
                           for row, caption in zip(batch, captions))
        write_json(progress_path, progress)
        print(f'Evaluated {len(predictions):,} / {len(rows):,} images', flush=True)
    return {field: progress[field] for field in ('correct', 'total', 'predictions')}
