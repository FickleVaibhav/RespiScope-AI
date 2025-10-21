import argparse
import numpy as np
import matplotlib.pyplot as plt
from respiscope.preprocess import wav_to_mel_image_array, load_repo_mat_images
from pathlib import Path

def compare(wav_path, mat_path=Path('Data')/'imgs_64_38.mat', sample_index=0):
    repo_data, key = load_repo_mat_images(str(mat_path))
    print('Found key:', key)
    print('repo_data shape:', np.shape(repo_data))
    arr = None
    s = np.shape(repo_data)
    if len(s)>=3 and s[1]==64 and s[2]==38:
        arr = repo_data[sample_index]
    elif len(s)>=3 and s[0]==64 and s[1]==38 and len(s)>2:
        arr = repo_data[:,:,sample_index]
    else:
        arr = np.asarray(repo_data)
        arr = arr.reshape(64,38)
    my_img = wav_to_mel_image_array(wav_path)[:,:,0]
    def norm(x):
        x = np.array(x, dtype=float)
        x = (x - x.min()) / (x.max() - x.min() + 1e-8)
        return x
    repo_img = norm(arr)
    mine = norm(my_img)
    plt.figure(figsize=(8,4))
    plt.subplot(1,2,1); plt.title('Repo sample'); plt.imshow(repo_img, origin='lower', aspect='auto')
    plt.subplot(1,2,2); plt.title('My gen'); plt.imshow(mine, origin='lower', aspect='auto')
    plt.show()

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('wav', help='wav file to generate spectrogram from')
    parser.add_argument('--mat', default='Data/imgs_64_38.mat')
    parser.add_argument('--index', type=int, default=0)
    args = parser.parse_args()
    compare(args.wav, args.mat, args.index)
