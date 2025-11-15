import sys
import numpy as np
from bvh import Bvh
from scipy.spatial.transform import Rotation as R
import math
import torch
import pyrender
import imageio
import trimesh
import platform
import os
if platform.system() == "Linux":
    os.environ['PYOPENGL_PLATFORM'] = 'egl'
from tqdm import tqdm

import smplx
from smplx import SMPL

import trimesh.visual
os.environ['DISPLAY'] = ':1'

from smplx_visualization import euler_to_rotation_matrix, create_raymond_lights

WIDTH = 800
HEIGHT = 600
FOCAL_LENGTH = 500

SMPL_JOINT_NAMES = [
    "pelvis",
    "left_hip",
    "right_hip",
    "spine1",
    "left_knee",
    "right_knee",
    "spine2",
    "left_ankle",
    "right_ankle",
    "spine3",
    "left_foot",
    "right_foot",
    "neck",
    "left_collar",
    "right_collar",
    "head",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hand",
    "right_hand",
]

JOINT_MAP = {
    # 'BVH joint name': 'SMPL joint index'
    'Hips': SMPL_JOINT_NAMES.index('pelvis'),
    'Chest': SMPL_JOINT_NAMES.index('spine1'),
    'Chest2': SMPL_JOINT_NAMES.index('spine2'),
    'Chest3': SMPL_JOINT_NAMES.index('spine3'),
    # 'Chest4': SMPL_JOINT_NAMES.index('spine4'),
    'Neck': SMPL_JOINT_NAMES.index('neck'),
    'Head': SMPL_JOINT_NAMES.index('head'),
    'LeftCollar': SMPL_JOINT_NAMES.index('left_collar'),
    'LeftShoulder': SMPL_JOINT_NAMES.index('left_shoulder'),
    'LeftElbow': SMPL_JOINT_NAMES.index('left_elbow'),
    'LeftWrist': SMPL_JOINT_NAMES.index('left_wrist'),
    'RightCollar': SMPL_JOINT_NAMES.index('right_collar'),
    'RightShoulder': SMPL_JOINT_NAMES.index('right_shoulder'),
    'RightElbow': SMPL_JOINT_NAMES.index('right_elbow'),
    'RightWrist': SMPL_JOINT_NAMES.index('right_wrist'),
    'LeftHip': SMPL_JOINT_NAMES.index('left_hip'),
    'LeftKnee': SMPL_JOINT_NAMES.index('left_knee'),
    'LeftAnkle': SMPL_JOINT_NAMES.index('left_ankle'),
    'LeftToe': SMPL_JOINT_NAMES.index('left_foot'), #(Note: SMPL does not have separate toe joints)
    'RightHip': SMPL_JOINT_NAMES.index('right_hip'),
    'RightKnee': SMPL_JOINT_NAMES.index('right_knee'),
    'RightAnkle': SMPL_JOINT_NAMES.index('right_ankle'),
    'RightToe': SMPL_JOINT_NAMES.index('right_foot'), #(Note: SMPL does not have separate toe joints)
}

def bvh_to_smpl(bvh_file):
    with open(bvh_file, 'r') as f:
        mocap = Bvh(f.read())
    num_frames = mocap.nframes  # 使用实际的帧数
    # num_frames = 100

    num_frames_downsampled = math.ceil(num_frames)

    smpl_poses = np.zeros((num_frames_downsampled, 72))
    smpl_trans = np.zeros((num_frames_downsampled, 3))
    bvh_joint_names = set(mocap.get_joints_names())
    # print(bvh_joint_names)

    rotation_correction = R.from_euler('XYZ', [0, 0, 0], degrees=True)

    for i in range(0, num_frames, 1):
        print('Processing frame {}/{}'.format(i, num_frames), end='\r')
        for joint_name, joint_index in JOINT_MAP.items():
            # print(joint_name, joint_index)

            # 修改这里：使用BVH文件中的实际旋转顺序 Yrotation Xrotation Zrotation
            # 对应的欧拉角顺序是 'YXZ'
            rotation = R.from_euler('YXZ', mocap.frame_joint_channels(i, joint_name, ['Yrotation', 'Xrotation', 'Zrotation']), degrees=True)

            if joint_name == 'Hips':
                # rotation = rotation * rotation_correction
                rotation = rotation_correction * rotation

            smpl_poses[i, 3 * joint_index:3 * (joint_index + 1)] = rotation.as_rotvec()

            if joint_name == 'Hips':
                x, y, z = mocap.frame_joint_channels(i, joint_name, ['Xposition', 'Yposition', 'Zposition'])
                smpl_trans[i] = np.array([x, -z, y])

    # mirror
    # smpl_trans[:, 1] *= -1

    scale_factor = 0.009
    smpl_trans *= scale_factor

    return smpl_trans, smpl_poses

import pickle

def save_pkl(output_file, smpl_trans, smpl_poses, gender='female', model_type='smpl', frame_rate=30, smpl_scaling=1.0):
    data = {
        'smpl_trans': smpl_trans.astype(np.float32),
        'smpl_poses': smpl_poses.astype(np.float32),
        'smpl_scaling' : np.array([smpl_scaling], dtype=np.float32), 
    }
    with open(output_file, 'wb') as f:
        pickle.dump(data, f)
        
        
def generate_smpl(model, trans, poses):
    comp_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = model.to(comp_device)
    fId = 0
    root_orient = torch.Tensor(poses[:, :3]).to(comp_device)
    pose_body = torch.Tensor(poses[:, 3:]).to(comp_device)
    transl = torch.Tensor(trans[:]).to(comp_device)
    print(root_orient.shape, pose_body.shape, transl.shape)
    out = model(body_pose=pose_body, global_orient=root_orient,transl=transl)
    # joint_loc = body.Jtr[0] + transl
    
    return out, transl

if __name__ == '__main__':
    
    bvh_file = './BentForward_FW.bvh'
    output_file = './BentForward_FW.pkl'

    with open(bvh_file, 'r') as f:
        mocap = Bvh(f.read())
    num_frames = mocap.nframes  # 使用实际的帧数
    
    model_path = './smpl/SMPL_NEUTRAL.pkl'
    smpl_model = SMPL(model_path=model_path, num_betas=10, use_pca=False, use_face_contour=True, batch_size=num_frames).cuda()
    
    fps = 30
    


    smplx_trans, smplx_poses = bvh_to_smpl(bvh_file)
    print(smplx_trans.shape, smplx_poses.shape)
    out, trans = generate_smpl(smpl_model, smplx_trans, smplx_poses)
    

    renderer = pyrender.OffscreenRenderer(viewport_width=WIDTH, viewport_height=HEIGHT)
    material = pyrender.MetallicRoughnessMaterial(
            metallicFactor=0.0,
            alphaMode='OPAQUE',
            baseColorFactor=(*(1.0, 1.0, 0.5), 1.0))
    scene = pyrender.Scene(bg_color=[*(0, 0, 0), 0.0],
                               ambient_light=(0.3, 0.3, 0.3))
    frames = []
    vertices = out.vertices.cpu().detach().numpy()
    for i in tqdm(range(out.vertices.shape[0])):
        tri_mesh = trimesh.Trimesh(vertices[i],
                                   smpl_model.faces)
        
        side_rot = trimesh.transformations.rotation_matrix(
                np.radians(90), [0, 1, 0])
        top_rot = trimesh.transformations.rotation_matrix(
                np.radians(-45), [0, 1, 0])
        tri_mesh.apply_transform(side_rot)
        tri_mesh.apply_transform(top_rot)

        mesh = pyrender.Mesh.from_trimesh(tri_mesh, material=material)

        # 修改摄像头位置和朝向 - 右上角视角
        camera_pose = np.eye(4)
        # 摄像头位置：右上角，距离人物约3个单位
        camera_pose[:3, 3] = trans.cpu()[i] + np.array([2, 2, 2])  
        # 摄像头朝向：对准人物中心
        # 计算看向人物的方向向量
        look_direction = trans.cpu()[i] - camera_pose[:3, 3]
        look_direction = look_direction / np.linalg.norm(look_direction)
        
        # 使用lookat矩阵来确保摄像头对准人物
        from scipy.spatial.transform import Rotation as R
        # 计算摄像头旋转矩阵，使其z轴指向人物
        z_axis = -look_direction  # 摄像头的-z轴指向目标
        x_axis = np.cross(np.array([0, 1, 0]), z_axis)  # 假设上方向为y轴
        x_axis = x_axis / np.linalg.norm(x_axis)
        y_axis = np.cross(z_axis, x_axis)
        
        camera_pose[:3, 0] = x_axis
        camera_pose[:3, 1] = y_axis
        camera_pose[:3, 2] = z_axis

        camera_center = [WIDTH / 2, HEIGHT / 2]
        camera = pyrender.IntrinsicsCamera(fx=FOCAL_LENGTH, fy=FOCAL_LENGTH,
                                           cx=camera_center[0], cy=camera_center[1], zfar=1e12)

        scene.clear()
        scene.add(camera, pose=camera_pose)
        scene.add(mesh)

        light_nodes = create_raymond_lights()
        for node in light_nodes:
            scene.add_node(node)

        color, depth = renderer.render(scene)
        frames.append(color)

    print("Saving the generated frames as mp4 file...")
    imageio.mimsave(f'test_top_right.mp4', frames, fps=float(fps))
    
    

    # with open(bvh_file, 'r') as f:
    #     mocap = Bvh(f.read())
    #     frame_rate = 1.0 / mocap.frame_time
    # print('frame_rate: ', frame_rate)
    # save_pkl(output_file,smplx_trans,smplx_poses,frame_rate)