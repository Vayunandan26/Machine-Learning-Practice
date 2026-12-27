#Sigmoid function derived using just numpy
#Formula for sigmoid activation function is σ(x)= 1/(1+e^-x)
#When used this function for each scalar value x a sigmoid value is returned 
#Input x might be scalar, list or a nested list 

import numpy as np 

def sigmoid(n : list | float):

    x = np.asarray(n, dtype=float)
    z = np.exp(-np.abs(x))
    result = np.where(x>=0, 1/(1+z), z/(1+z))

    return result[()]

sig = sigmoid([290,-385])
print(sig)