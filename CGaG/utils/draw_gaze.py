import os
import cv2
import numpy as np
from PIL import Image
from gtools import draw_gaze

def read_label(label_path, head=True):
    
    if label_path.endswith('.label'):
        with open(label_path, 'r') as file:
            info = file.readlines()
            if head:
                info.pop(0)
            return info

    all_info = []
    l_list = os.listdir(label_path)
    l_list.sort()
    for label in l_list:
        with open(os.path.join(label_path, label), 'r') as file:
            info = file.readlines()
            if head:
                info.pop(0)
            all_info.extend(info)
    
    return all_info



def draw_diap(label_path, image_path, save_path, head=True):
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    
    i_list = read_label(label_path, head=head)
    
    for i in i_list:
        info = i.split(' ')
        face, gaze = info[0], info[6]
        gaze = np.array(gaze.split(",")).astype("float")
        # image = Image.open(os.path.join(image_path, face))
        image = cv2.imread(os.path.join(image_path, face))
        # h, w = image.size
        image_out = draw_gaze(image, (112, 112), gaze)
        path = face.split('/')
        path = path[0] + '/' + path[1]
        if not os.path.exists(os.path.join(save_path, path)):
            os.makedirs(os.path.join(save_path, path))
        print(os.path.join(save_path, face))
        cv2.imwrite(os.path.join(save_path, face), image_out)


def draw_mpii(label_path, image_path, save_path):
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    
    i_list = read_label(label_path, True)
    
    for i in i_list:
        info = i.split(' ')
        face, gaze = info[0], info[1]
        gaze = np.array(gaze.split(",")).astype("float")
        image = cv2.imread(os.path.join(image_path, face))
        # h, w = image.size
        image_out = draw_gaze(image, (112, 112), gaze)
        path = face.split('/')
        path = path[0] + '/' + path[1]
        
        if not os.path.exists(os.path.join(save_path, path)):
            os.makedirs(os.path.join(save_path, path))
        print(os.path.join(save_path, face))
        cv2.imwrite(os.path.join(save_path, face), image_out)



def draw_gazecapture(label_path, image_path, save_path):
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    
    i_list = read_label(label_path, True)

    print(len(i_list))
    
    for i in i_list:
        info = i.split(' ')
        face, gaze = info[0], info[1]
        gaze = np.array(gaze.split(",")).astype("float")
        image = cv2.imread(os.path.join(image_path, face))
        ih, iw, _ = image.shape
        image_out = draw_gaze(image, (112, 112), gaze)
        path = face.split('/')
        path = path[0]
        
        if not os.path.exists(os.path.join(save_path, path)):
            os.makedirs(os.path.join(save_path, path))
        print(os.path.join(save_path, face))
        cv2.imwrite(os.path.join(save_path, face), image_out)

def draw_xgaze(label_path, image_path, save_path, head=True):
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    
    i_list = read_label(label_path, head=head)

    print(len(i_list))
    
    for i in i_list:
        info = i.split(' ')
        face, gaze = info[0], info[1]
        gaze = np.array(gaze.split(",")).astype("float")
        image = cv2.imread(os.path.join(image_path, face))
        ih, iw, _ = image.shape
        image_out = draw_gaze(image, (112, 112), gaze)
        path = face.split('/')
        path = path[0]
        
        if not os.path.exists(os.path.join(save_path, path)):
            os.makedirs(os.path.join(save_path, path))
        print(os.path.join(save_path, face))
        cv2.imwrite(os.path.join(save_path, face), image_out)


def draw_gaze360(label_path, image_path, save_path, head=True):
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    
    i_list = read_label(label_path, head=head)

    print(len(i_list))
    
    for i in i_list:
        info = i.split(' ')
        face, gaze = info[0], info[1]
        gaze = np.array(gaze.split(",")).astype("float")
        image = cv2.imread(os.path.join(image_path, face))
        image_out = draw_gaze(image, (112, 112), gaze)
        path = face.split('/')
        path = path[0] + '/' + path[1] + '/' + path[2]
        
        if not os.path.exists(os.path.join(save_path, path)):
            os.makedirs(os.path.join(save_path, path))
        print(os.path.join(save_path, face))
        cv2.imwrite(os.path.join(save_path, face), image_out)


def main():
    # label_path = '../../../dataset/MPIIFaceGaze/Label'
    # image_path = '../../../dataset/MPIIFaceGaze/Image'
    # save_path = '../../../dataset/MPIIFaceGaze/Image_gaze'
    # draw_mpii(label_path, image_path, save_path)

    # label_path = '../../../dataset/EyeDiap/Label'
    # image_path = '../../../dataset/EyeDiap/Image'
    # save_path = '../../../dataset/EyeDiap/Image_gaze'

    # label_path = '../../../dataset/EyeDiap_modify/Label'
    # image_path = '../../../dataset/EyeDiap_modify/Image'
    # save_path = '../../../dataset/EyeDiap_modify/Image_gaze'
    # draw_diap(label_path, image_path, save_path, head=True)

    # label_path = '../../../xgaze/train.label'
    # image_path = '../../../xgaze/'
    # save_path = '../../../xgaze/Image_gaze'

    # draw_xgaze(label_path, image_path, save_path, True)

    # label_path = '../../../cap/Label'
    # image_path = '../../../cap/Image'
    # save_path = '../../../cap/Image_gaze'
    # draw_gazecapture(label_path, image_path, save_path)

    label_path = '../../../dataset/gaze360/Label/train.label'
    image_path = '../../../dataset/gaze360/Image'
    save_path = '../../../dataset/gaze360/Image/Image_gaze'
    # label_path = '../../../Label/train.label'
    # image_path = '../../../Image'
    # save_path = '../../../Image/Image_gaze'

    draw_gaze360(label_path, image_path, save_path, True)



if __name__ == '__main__':
    main()