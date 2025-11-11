import random
import cv2
import os
import torch
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
import torchvision.transforms.functional as F

def pitchyaw_to_vector(pitchyaw):
    pitch = pitchyaw[0]
    yaw = pitchyaw[1]
    x = -np.cos(pitch) * np.sin(yaw)
    y = -np.sin(pitch)
    z = -np.cos(pitch) * np.cos(yaw)
    return np.array([x, y, z])

def vector_to_pitchyaw(vector):
    x, y, z = vector[0], vector[1], vector[2]
    pitch = np.arcsin(-y)
    yaw = np.arctan2(-x, -z)
    return np.array([pitch, yaw])

def Generate_Rotation_matrix(rad):
    return np.array([
            [np.cos(rad), -np.sin(rad)],
            [np.sin(rad), np.cos(rad)]
        ])

def Generate_Rotation_matrix_g(rad):
    return np.array([
            [np.cos(rad), -np.sin(rad), 0],
            [np.sin(rad), np.cos(rad), 0],
            [0, 0, 1.0]
        ])

def rad_to_rotation_matrix(rad, axis):
    cos_theta = np.cos(rad)
    sin_theta = np.sin(rad)

    if axis == 'x':
        rotation_matrix = np.array([[1.0, 0, 0],
                                    [0, cos_theta, -sin_theta],
                                    [0, sin_theta, cos_theta]])
    elif axis == 'y':
        rotation_matrix = np.array([[cos_theta, 0, sin_theta],
                                    [0, 1.0, 0],
                                    [-sin_theta, 0, cos_theta]])
    elif axis == 'z':
        rotation_matrix = np.array([[cos_theta, -sin_theta, 0],
                                    [sin_theta, cos_theta, 0],
                                    [0, 0, 1.0]])
    else:
        raise ValueError("Invalid axis value. Must be 'x', 'y' or 'z'.")

    return rotation_matrix

class MyRotateTransform():
    def __init__(self, rad_interval=np.pi/6):
        self.interval = rad_interval
        self.rad = 0
        self.angle = 0

    def __call__(self, x, pitchyaw, head=None):
        self.rad = random.uniform(-self.interval, self.interval)
        self.angle = np.rad2deg(self.rad)

        if isinstance(x, np.ndarray):
            rows, cols = x.shape[:2]
            x0, y0 = rows//2, cols//2
            rot_mat = cv2.getRotationMatrix2D((x0, y0), -self.angle, 1.0)
            img_rot = cv2.warpAffine(x, rot_mat, (rows, cols))
        else:
            img_rot = F.rotate(x, -self.angle)

        rot_mat_g = rad_to_rotation_matrix(-self.rad, 'z')

        gaze3d = pitchyaw_to_vector(pitchyaw)
        gaze_rot = np.matmul(gaze3d, rot_mat_g)
        gaze_rot = vector_to_pitchyaw(gaze_rot)
        gaze_rot = torch.from_numpy(gaze_rot).type(torch.FloatTensor)
        if head is not None:
            head3d = pitchyaw_to_vector(head)
            head_rot = np.matmul(head3d, rot_mat_g)
            head_rot = vector_to_pitchyaw(head_rot)
            head_rot = torch.from_numpy(head_rot).type(torch.FloatTensor)
        else:
            head_rot = None
        if head is not None:
            return img_rot, gaze_rot, head_rot
        else:
            return img_rot, gaze_rot
        
    
class MyRandomHorizontal():
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, img, gaze, head=None):
        if torch.rand(1) < self.p:
            newgaze = np.zeros([2])
            newgaze[0] = gaze[0]
            newgaze[1] = -gaze[1]
            newgaze = torch.from_numpy(newgaze).type(torch.FloatTensor)
            if isinstance(img, np.ndarray):
                img = cv2.flip(img, 1)
            else:
                img = transforms.functional.hflip(img)
            
            if head is not None:
                newhead = np.zeros([2])
                newhead[0] = head[0]
                newhead[1] = -head[1]
                newhead = torch.from_numpy(newhead).type(torch.FloatTensor)
            else:
                newhead = None  
            if head is not None:
                return img, newgaze, newhead
            else:
                return img, newgaze
        else:
            if head is not None:
                return img, gaze, head
            else:
                return img, gaze

class MyRotateTransform(object):
    def __init__(self, max_angle):
        self.max_angle = max_angle

    def __call__(self, image, gaze, head=None):
        angle = random.uniform(-self.max_angle, self.max_angle)
        
        # 旋转图像
        if isinstance(image, np.ndarray):
            h, w = image.shape[:2]
            center = (w // 2, h // 2)
            M = cv2.getRotationMatrix2D(center, angle * 180 / np.pi, 1.0)
            rotated_image = cv2.warpAffine(image, M, (w, h))
        else:
            rotated_image = transforms.functional.rotate(image, angle * 180 / np.pi)
        
        # 旋转gaze和head向量
        rotation_matrix = Generate_Rotation_matrix(angle)
        rotated_gaze = torch.from_numpy(rotation_matrix @ gaze.numpy()).type(torch.FloatTensor)
        
        if head is not None:
            rotated_head = torch.from_numpy(rotation_matrix @ head.numpy()).type(torch.FloatTensor)
            return rotated_image, rotated_gaze, rotated_head, angle
        else:
            return rotated_image, rotated_gaze, angle

class AddGaussianNoise(object):
    def __init__(self, mean=0.0, std=1.0):
        self.mean = mean
        self.std = std

    def __call__(self, tensor):
        noise = torch.randn_like(tensor) * self.std + self.mean
        noisy_tensor = tensor + noise
        return noisy_tensor


# by beihang
def draw_gaze(image_in, eye_pos, pitchyaw, length=120.0, thickness=2, color=(0, 0, 255)):
    """Draw gaze angle on given image with a given eye positions."""
    image_out = image_in
    if len(image_out.shape) == 2 or image_out.shape[2] == 1:
        image_out = cv2.cvtColor(image_out, cv2.COLOR_GRAY2BGR)
    dx = -length * np.sin(pitchyaw[1])
    dy = -length * np.sin(pitchyaw[0])
    cv2.arrowedLine(image_out, tuple(np.round(eye_pos).astype(np.int32)),
                   tuple(np.round([eye_pos[0] + dx, eye_pos[1] + dy]).astype(int)), color,
                   thickness, cv2.LINE_AA, tipLength=0.2)
    return image_out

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

def main():
    label_path = '../../../xgaze/source.label'
    image_path = '../../../xgaze/'
    save_path = '../../../xgaze/Image_gaze'
    i_list = read_label(label_path)
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    
    i_list = read_label(label_path, head=False)

    rot = MyRotateTransform(np.pi / 6)

    print(len(i_list))
    
    for i in i_list:
        info = i.split(' ')
        face, gaze, head = info[0], info[1], info[2]
        gaze = np.array(gaze.split(",")).astype("float")
        head = np.array(head.split(",")).astype("float")
        image = cv2.imread(os.path.join(image_path, face))
        
        image_rot, gaze_rot, head_rot, angle = rot(image, gaze, head)
        
        image_o = draw_gaze(image, (112, 112), gaze)
        image_r = draw_gaze(image_rot, (112, 112), gaze_rot)

        path = face.split('/')
        path = path[0]

        image_con = np.concatenate((image_o, image_r), axis=1)

        cv2.imshow(f'{angle}', image_con)
        cv2.waitKey(0)



if __name__ == '__main__':
    # vector = np.array([0, 0, -1])
    # py1 = vector_to_pitchyaw(vector)
    # py2 = GazeTo2d(vector)
    # import pdb
    # pdb.set_trace()


    # pitchyaw = np.array([0.0, 0.0])
    # vector = pitchyaw_to_vector(pitchyaw)
    # vector2 = GazeTo3d(pitchyaw)
    # print(vector, vector2)


    # vector = np.array([0, 1, 1])
    # mat = rad_to_rotation_matrix(np.pi/2, 'z')
    # vector2 = np.matmul(mat, vector)
    # mat_2 = rad_to_rotation_matrix(-np.pi/2, 'z')
    # vector3 = np.matmul(mat_2, vector2)
    # print(vector, vector2, vector3)
    main()
    