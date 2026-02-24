import numpy as np

def centre_crop(img, size, centre):
    img_new = np.zeros((size,size))
    h1 = np.amin([size//2, centre[0]])
    h2 = np.amin([size//2, img.shape[0]-centre[0]])
    w1 = np.amin([size//2, centre[1]])
    w2 = np.amin([size//2, img.shape[1]-centre[1]])
    # print(centre[1]-w1)
    # print(centre[1]+w2)
    img_new[size//2-h1:size//2+h2,size//2-w1:size//2+w2] = img[centre[0]-h1:centre[0]+h2,centre[1]-w1:centre[1]+w2]
    return img_new