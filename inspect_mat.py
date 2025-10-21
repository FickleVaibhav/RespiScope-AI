import scipy.io as sio
from pathlib import Path
MAT_PATH = Path('Data') / 'imgs_64_38.mat'

def inspect_mat(mat_path=MAT_PATH):
    mat = sio.loadmat(str(mat_path))
    print('Top-level keys:', [k for k in mat.keys() if not k.startswith('__')])
    for k,v in mat.items():
        if k.startswith('__'): continue
        try:
            print(k, '->', getattr(v, 'shape', type(v)))
        except Exception:
            print(k, '->', type(v))

if __name__ == '__main__':
    inspect_mat()
