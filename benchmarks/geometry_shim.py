import numpy as np
import quaternion

def cartesian_to_polar(x,y):return np.sqrt(x*x+y*y),np.arctan2(y,x)
def quaternion_from_coeff(v):return np.quaternion(v[3],v[0],v[1],v[2])
def quaternion_rotate_vector(q,v):return quaternion.rotate_vectors(q,v)
