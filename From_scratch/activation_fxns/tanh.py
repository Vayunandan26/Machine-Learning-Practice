#Tanh function derived using just numpy
#Formula for tanh activation function is tanh(x) = e^x - e^-x/ e^x + e^-x
#When used this function for each scalar value x a tanh value is returned 
#Input x might be scalar, list or a nested list 

import numpy as np 

def tanh(n: list|float):
    z = np.asarray(n, dtype=float)
    #multiply the whole formula with e^-x which gives us 1 and e^-2x 
    t = np.exp(-2 *(np.abs(z))) # e^-2x 
    th = np.sign(z) * (1-t) / (1+t)

    return th[()]

tnh = tanh([-1.89, 2.34])
print(tnh)