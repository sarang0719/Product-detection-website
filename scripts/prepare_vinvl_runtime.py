"""Adapt the downloaded July 2021 Microsoft inference code to current torchvision."""
from pathlib import Path

ROOT = Path('data/vinvl_detector/scene_graph_benchmark-main/maskrcnn_benchmark')


def prepare():
    for relative in ['layers/nms.py', 'layers/roi_align.py', 'layers/roi_pool.py',
                     'layers/sigmoid_focal_loss.py','layers/dcn/deform_conv_func.py',
                     'layers/dcn/deform_pool_func.py']:
        path = ROOT / relative
        source = path.read_text()
        line = 'from maskrcnn_benchmark import _C'
        if line in source and '    _C = None' not in source:
            path.write_text(source.replace(line, f'try:\n    {line}\nexcept ImportError:\n    _C = None'))
    path = ROOT/'modeling/rpn/anchor_generator.py'
    path.write_text(path.read_text().replace('dtype=np.float)', 'dtype=float)'))
    path = ROOT/'utils/imports.py'
    path.write_text(path.read_text().replace('if torch._six.PY3:', 'if True:'))
    path = ROOT/'data/__init__.py'
    source = path.read_text()
    if 'def make_data_loader' not in source:
        source = source.replace('from .build import make_data_loader', (
            'def make_data_loader(*args, **kwargs):\n'
            '    from .build import make_data_loader as build\n'
            '    return build(*args, **kwargs)'
        ))
        path.write_text(source)


if __name__ == '__main__':
    prepare()
