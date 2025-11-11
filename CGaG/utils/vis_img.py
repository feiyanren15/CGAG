import os
from PIL import Image
import numpy as np
# image_path = '../../../img/mpii2mpii14'
# image_path = '../../../img/diap2diap1'
# image_path = '../../../img/eth2eth0'
image_path = '../../../vis/diap2'

# s t s2t t2s s2t_ t2s_ 

def crop_image(image):
    w, h = image.size
    image_list = []
    row = h//224
    col = w//224
    for i in range(row):
        for j in range(col):
            region = image.crop([j*226, i*226, j*226+228, i*226+228])
            image_list.append(region)
    return image_list


def stitched_image(image_path):
    """
    input is image_path
    """
    save_path = os.path.join(image_path, 'stitched')
    os.makedirs(save_path, exist_ok=True)
    image_list = os.listdir(image_path)
    image_list.sort()
    # s s2t s2t_ t t2s t2s_
    all_image = []
    for name in image_list:
        if name.endswith('.png'):
            image = Image.open(os.path.join(image_path, name))
            all_image.append(crop_image(image))
    for i in range(len(all_image[0])):
        s = all_image[0][i]
        s2t = all_image[1][i]
        s2t_ = all_image[2][i]
        t = all_image[3][i]
        t2s = all_image[4][i]
        t2s_ = all_image[5][i]
        # im_con = np.concatenate((s, t, s2t, s2t_, t2s, t2s_), axis=1)
        im_con = np.concatenate((s, t, s2t_, t2s_), axis=1)
        im_save = Image.fromarray(np.uint8(im_con))
        im_save.save(os.path.join(save_path, f'{str(i)}.png'))

def stitched_image_2(image_set, save_path):
    """
    input is image
    """
    all_image = []
    for image in image_set:
        all_image.append(crop_image(image))
    for i in range(len(all_image[0])):
        s = all_image[0][i]
        s2t = all_image[1][i]
        s2t_ = all_image[2][i]
        t = all_image[3][i]
        t2s = all_image[4][i]
        t2s_ = all_image[5][i]
        # im_con = np.concatenate((s, t, s2t, s2t_, t2s, t2s_), axis=1)
        im_con = np.concatenate((s, t, s2t_, t2s_), axis=1)
        im_save = Image.fromarray(np.uint8(im_con))
        im_save.save(os.path.join(save_path, f'{str(i)}.png'))

if __name__ == '__main__':
    # image = Image.open(os.path.join(image_path, 's.png'))
    # crop_image(image)
    l_file = os.listdir(image_path)
    for file in l_file:
        print(os.path.join(image_path, file))
        stitched_image(os.path.join(image_path, file))