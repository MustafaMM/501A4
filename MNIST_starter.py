import numpy as np
import idx2numpy
import network

# converts a 1d python list into a (1,n) row vector
def rv(vec):
    return np.array([vec])
    
# converts a 1d python list into a (n,1) column vector
def cv(vec):
    return rv(vec).T
        
# creates a (size,1) array of zeros, whose ith entry is equal to 1    
def onehot(i, size):
    vec = np.zeros(size)
    vec[i] = 1
    return cv(vec)


##################################################
# NOTE: make sure these paths are correct for your directory structure

# training data
trainingImageFile = "C:/Users/musta/OneDrive/Desktop/Fall2021/501/A4/Assignment 4/data/train-images.idx3-ubyte"
trainingLabelFile = "C:/Users/musta/OneDrive/Desktop/Fall2021/501/A4/Assignment 4/data/train-labels.idx1-ubyte"

# testing data
testingImageFile = "C:/Users/musta/OneDrive/Desktop/Fall2021/501/A4/Assignment 4/data/t10k-images.idx3-ubyte"
testingLabelFile = "C:/Users/musta/OneDrive/Desktop/Fall2021/501/A4/Assignment 4/data/t10k-labels.idx1-ubyte"


# returns the number of entries in the file, as well as a list of integers
# representing the correct label for each entry
def getLabels(labelfile):
    file = open(labelfile, 'rb')
    file.read(4)
    n = int.from_bytes(file.read(4), byteorder='big') # number of entries
    
    labelarray = bytearray(file.read())
    labelarray = [b for b in labelarray]    # convert to ints
    file.close()
    
    return n, labelarray

# returns a list containing the pixels for each image, stored as a (784, 1) numpy array
def getImgData(imagefile):
    # returns an array whose entries are each (28x28) pixel arrays with values from 0 to 255.0
    images = idx2numpy.convert_from_file(imagefile) 
    
    # We want to flatten each image from a 28 x 28 to a 784 x 1 numpy array
    # CODE GOES HERE
    features = images.flatten()
    
    # convert to floats in [0,1] (only really necessary if you have other features, but we'll do it anyways)
    # CODE GOES HERE
    
   
    return features


# reads the data from the four MNIST files,
# divides the data into training and testing sets, and encodes the training vectors in onehot form
# returns a tuple (trainingData, testingData), each of which is a zipped array of features and labels
def prepData():
    ntrain, train_labels = getLabels(trainingLabelFile)

    # CODE GOES HERE
    train_features = getImgData(trainingImageFile)

    ntest, test_labels = getLabels(testingLabelFile)
    test_features = getImgData(testingImageFile)

    print(f"Number of training samples: {ntrain}")

    testingFeatures = test_features[ntrain:]
    testingLabels = test_labels[ntrain:]
    print(f"Number of testing samples: {ntest}")

    trainingData = zip(train_features, train_labels)
    testingData = zip(test_features, test_labels)
       
    return (trainingData, testingData)

'''
    # CODE GOES HERE
    train_features = getImgData(trainingImageFile)

    ntest, test_labels = getLabels(testingLabelFile)
    test_features = getImgData(testingImageFile)

    trainingFeatures = train_features[ntrain]
    #trainingLabels = [onehot(label, 10) for label in train_labels[ntrain]]    # training labels should be in onehot form
    trainingLabels = [ntrain]

    print(f"Number of training samples: {ntrain}")

    testingFeatures = test_features[ntest]
    testingLabels = [ntest]

    print(f"Number of testing samples: {ntest}")

    trainingData = zip(trainingFeatures, trainingLabels)
    testingData = zip(testingFeatures, testingLabels)
       
    return (trainingData, testingData)
'''

###################################################


trainingData, testingData = prepData()

net = network.Network([784,10,10])
net.SGD(trainingData, 10, 10, .1, test_data = testingData)





        