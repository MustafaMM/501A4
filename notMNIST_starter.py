import numpy as np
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

    
#################################################################

# reads the data from the notMNIST.npz file,
# divides the data into training and testing sets, and encodes the training vectors in onehot form
# returns a tuple (trainingData, testingData), each of which is a zipped array of features and labels
def prepData():
    # loads the four arrays specified.
    # train_features and test_features are arrays of (28x28) pixel values from 0 to 255.0
    # train_labels and test_labels are integers from 0 to 9 inclusive, representing the letters A-J
    with np.load("C:/Users/musta/OneDrive/Desktop/Fall2021/501/A4/Assignment 4/data/notMNIST.npz", allow_pickle=True) as f:
        train_features, train_labels = f['x_train'], f['y_train']
        test_features, test_labels = f['x_test'], f['y_test']
        
    # need to rescale, flatten, convert training labels to one-hot, and zip appropriate components together
    # CODE GOES HERE
    #First I normalize it
    trainingFeaturesNorm =  np.linalg.norm(train_features)
    testFeaturesNorm =  np.linalg.norm(test_features)

    #Then I flatten the arrys
    trainingFeatures = trainingFeaturesNorm.flatten()
    testingFeatures = testFeaturesNorm.flatten()

    #I then get the labels, and onehot the training label
    trainingLabels = [onehot(label, 10) for label in train_labels]
    testingLabels = test_labels

    #Finally, I zip the appropriate components
    trainingData = zip(trainingFeatures, trainingLabels)
    testingData = zip(testingFeatures, testingLabels)
       
    return (trainingData, testingData)
    
###################################################################


trainingData, testingData = prepData()

net = network.Network([784,10])
net.SGD(trainingData, 10, 10, 10, test_data = testingData)








