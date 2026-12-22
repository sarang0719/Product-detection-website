"""Wire the upstream Oscar captioning entrypoint without modifying its checkout."""
import os
import sys
from pathlib import Path


def integrate(source):
    edits = [
        ('    args = parser.parse_args()', '    add_hybrid_args(parser)'),
        ('    model.to(args.device)', '    model = wrap_model(args, model)'),
        ('                outputs = model(**inputs)', '                add_dino_inputs(inputs, img_keys, args, args.device)'),
        ('    def _ids_to_captions(all_ids):', '    add_dino_inputs(inputs, img_keys, args, args.device)'),
    ]
    for line, extra in edits:
        if source.count(line) != (2 if 'outputs =' in line else 1) or extra in source.splitlines():
            raise RuntimeError(f'Expected unpatched Oscar source at {line.strip()}')
        source = source.replace(line, extra + '\n' + line)
    source = source.replace("args.device = torch.device('cuda')",
        "args.device = torch.device('cuda' if torch.cuda.is_available() and not args.no_cuda else 'cpu')")
    source = source.replace("train_args = torch.load(", "train_args = load_training_args(")
    source = source.replace("scheduler.step()\n                optimizer.step()",
                            "optimizer.step()\n                scheduler.step()")
    source = source.replace("torch.Tensor(features)", "torch.from_numpy(features.copy())")
    return source.replace("self.cfg = load_from_yaml_file(yaml_file)", "self.cfg = load_yaml(yaml_file)")


def load_yaml(filename):
    import yaml
    return yaml.safe_load(Path(filename).read_text())


def load_training_args(filename):
    import argparse
    import torch
    if hasattr(torch.serialization, 'safe_globals'):
        with torch.serialization.safe_globals([argparse.Namespace]):
            return torch.load(filename, map_location='cpu', weights_only=True)
    return torch.load(filename, map_location='cpu')


if __name__ == '__main__':
    from hybrid.oscar_hooks import add_hybrid_args, add_dino_inputs, wrap_model
    root = Path(os.getenv('OSCAR_ROOT', 'Oscar')).resolve()
    sys.path.insert(0, str(root))
    if Path('data/oscar_deps/transformers/pytorch_transformers').is_dir():
        sys.path.insert(0, str(Path('data/oscar_deps').resolve()))
    entry = root / 'oscar/run_captioning.py'
    exec(compile(integrate(entry.read_text()), str(entry), 'exec'), dict(
        load_yaml=load_yaml, load_training_args=load_training_args,
        __name__='__main__', __file__=str(entry), add_hybrid_args=add_hybrid_args,
        add_dino_inputs=add_dino_inputs, wrap_model=wrap_model))
