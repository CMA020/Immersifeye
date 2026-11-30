import json
import numpy as np

def matrix_to_euler_angles(matrix):
    R = np.array(matrix).reshape(4,4)[:3,:3]
    sin_pitch = -R[2,0]
    if abs(sin_pitch) >= 1.0 - 1e-6:
        pitch = np.sign(sin_pitch) * np.pi/2
        return 0.0, pitch, 0.0
    
    pitch = np.arcsin(sin_pitch)
    cos_pitch = np.cos(pitch)
    yaw = np.arctan2(R[1,0]/cos_pitch, R[0,0]/cos_pitch)
    roll = np.arctan2(R[2,1]/cos_pitch, R[2,2]/cos_pitch)
    return yaw, pitch, roll

def euler_to_rotation_matrix(yaw, pitch):
    roll = np.pi/2
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cr, sr = np.cos(roll), np.sin(roll)
    Rz = np.array([[cy,-sy,0],[sy,cy,0],[0,0,1]])
    Ry = np.array([[cp,0,sp],[0,1,0],[-sp,0,cp]])
    Rx = np.array([[1,0,0],[0,cr,-sr],[0,sr,cr]])
    return Rz @ Ry @ Rx

def set_roll_to_ninety(matrix):
    matrix = np.array(matrix).reshape(4,4)
    translation = matrix[:3,3]
    yaw, pitch, _ = matrix_to_euler_angles(matrix)
    new_rotation = euler_to_rotation_matrix(yaw, pitch)
    new_matrix = np.eye(4)
    new_matrix[:3,:3] = new_rotation
    new_matrix[:3,3] = translation
    return new_matrix.flatten().tolist()

def modify_matrix_z(matrix_str, z_increment):
    modified = [float(x) for x in json.loads(matrix_str)]
    modified[11] += z_increment
    return '[' + ','.join(f"{x:.15g}" for x in modified) + ']'

def modify_matrix_z_list(matrix, z_increment):
    modified = [float(x) for x in matrix]
    modified[11] += z_increment
    return modified

def translate_matrix_xyz_list(matrix, dx, dy, dz):
    modified = np.array(matrix).reshape(4, 4)
    modified[0, 3] += dx
    modified[1, 3] += dy
    modified[2, 3] += dz
    return modified.flatten().tolist()

def rotate_matrix_z_list(matrix, angle_degrees):
    matrix = np.array(matrix).reshape(4, 4)
    R = matrix[:3, :3]
    sin_pitch = -R[2, 0]
    cos_pitch = np.sqrt(1 - sin_pitch**2)
    yaw = np.arctan2(R[1, 0], R[0, 0]) if abs(cos_pitch) > 1e-10 else 0
    roll = np.arctan2(R[2, 1], R[2, 2]) if abs(cos_pitch) > 1e-10 else 0

    new_yaw = yaw + np.deg2rad(angle_degrees)
    pitch = np.arcsin(-R[2, 0])
    
    R_z = np.array([[np.cos(new_yaw), -np.sin(new_yaw), 0], [np.sin(new_yaw), np.cos(new_yaw), 0], [0, 0, 1]])
    R_y = np.array([[np.cos(pitch), 0, np.sin(pitch)], [0, 1, 0], [-np.sin(pitch), 0, np.cos(pitch)]])
    R_x = np.array([[1, 0, 0], [0, np.cos(roll), -np.sin(roll)], [0, np.sin(roll), np.cos(roll)]])
    
    new_matrix = np.eye(4)
    new_matrix[:3, :3] = R_z @ R_y @ R_x
    new_matrix[:3, 3] = matrix[:3, 3]
    return new_matrix.flatten().tolist()