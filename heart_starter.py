import csv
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

# given a data point, mean, and standard deviation, returns the z-score
def standardize(x, mu, sigma):
    return ((x - mu)/sigma)
    

##############################################

def getDataFromSample(sample):
    
    # Row
    row = sample[0]

	#sbp
    mean = 138.3268398
    stdDeviationfst = 20.49631718
    sbp = cv([standardize(float(sample[1]), mean, stdDeviationfst)])

    # Tobaco
    meanTwo = 3.635649351
    stdDeviationScnd = 4.593024078
    tobaco = cv([standardize(float(sample[2]), meanTwo, stdDeviationScnd)])
    
    # ldl
    meanThree = 4.740324675
    stdDeviationThr = 2.070909161
    ldl = cv([standardize(float(sample[3]), meanThree, stdDeviationThr)])
    
    # Adiposity
    meanFour = 25.4067316
    stdDeviationfourth = 7.780698596
    adiposity = cv([standardize(float(sample[4]), meanFour, stdDeviationfourth)])
    
    # Family History
    if (sample[5] == "Present"):
        availability = 0
    elif (sample[5] == "Absent"):
        availability = 1
    else:
        print("Data processing error. Exiting program.")
        quit()  
    
    famhist = onehot(availability, 2)

    # typea
    meanFive = 53.1038961
    stdDeviationFive = 9.817534116
    typea = cv([standardize(float(sample[6]), meanFive, stdDeviationFive)])
    
    # Obesity
    meanSix = 26.04411255
    stdDeviationSix = 4.213680227
    obesity = cv([standardize(float(sample[7]), meanSix, stdDeviationSix)])

    # Alcohol
    meanSeven = 17.04439394
    stdDeviationSeven = 24.48105869
    alohol = cv([standardize(float(sample[8]), meanSeven, stdDeviationSeven)])

    # Age
    age = int(sample[9]) / 64 # Becuase 64 is the highest age, so 64/64 is 1 (max value) and the rest between 0 and 1

    # Children
    #meanEight = 0.346320346
    #stdDeviationEight = 0.476312537
    #children = cv([standardize(float(sample[9]), meanEight, stdDeviationEight)])

    # concatenate results to get feature vector
    features = np.concatenate((row, sbp, tobaco, ldl, adiposity, famhist, typea, obesity, alohol, age))

    label = int(sample[10])
    
    # return as a tuple
    return (features, label)



# reads number of data points, feature vectors and their labels from the given file
# and returns them as a tuple
def readData(filename):

    # CODE GOES HERE
    with open(filename, newline='') as datafile:
        reader = csv.reader(datafile)        
        next(reader, None)  # skip the header row
        
        n = 0
        features = []
        labels = []
        
        for row in reader:
            featureVec, label = getDataFromSample(row)
            features.append(featureVec)
            labels.append(label)
            n = n + 1

    print(f"Number of data points read: {n}")
    
    return n, features, labels


################################################

# reads the data from the heart.csv file,
# divides the data into training and testing sets, and encodes the training vectors in onehot form
# returns a tuple (trainingData, testingData), each of which is a zipped array of features and labels
def prepData():

    n, features, labels = readData('C:/Users/musta/OneDrive/Desktop/Fall2021/501/A4/Assignment 4/data/heart.csv')

    # CODE GOES HERE
    ntrain = int(n * 5/6)    
    ntest = n - ntrain

    # split into training and testing data
    trainingFeatures = features[:ntrain]
    trainingLabels = [onehot(label, 2) for label in labels[:ntrain]]    # training labels should be in onehot form

    print(f"Number of training samples: {ntrain}")

    testingFeatures = features[ntrain:]
    testingLabels = labels[ntrain:]
    print(f"Number of testing samples: {ntest}")

    trainingData = zip(trainingFeatures, trainingLabels)
    testingData = zip(testingFeatures, testingLabels)

    return (trainingData, testingData)


###################################################


trainingData, testingData = prepData()

net = network.Network([9,10,2])
net.SGD(trainingData, 10, 10, .1, test_data = testingData)


       