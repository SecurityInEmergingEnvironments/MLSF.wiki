[TOC]

# Machine Learning Security Framework( MLSF )

In an application that employs machine learning to make decisions about the data in it's environment, there is a common problem that occurs when the environment begins to change. The data that was intially used to train the model may no longer be a good representation of the current state of an environment, so new data must be collected from the new environment to re-train the model so that it once again performs well. This is called *concept drift*.

In a rapidly changing environment, re-training of a model may occur frequently, and may also depend on data that is collected from external sources that cannot be trusted. This is a security concern, because the new untrusted data may have a significant impact on the resulting model, such that it makes decisions on new data poorly.

MLSF is a simulation framework designed to facilitate the easy testing of machine learning algorithms in an incrementally learning setting. Applications may be deployed within MLSF that contain a pluggable defense mechanism and machine learning algorithm to easily test the ability of a defense to stop various attacks. Various bits of information are continually collected while the simulation is running, also allowing for easy reporting on the simulation as well as easy comparison of multiple simulation runs.

##Setting up your environment

MLSF is written using Python 2.7 and supports sklearn algorithms by default in the module library.

###Prerequisites

OS packages:( apt-get install )

- Python 2.7

Python libraries:( pip install )

- sklearn
- Pyro4
- matplotlib

1. clone this repository using 'git clone'
2. Add MLSF directory to $PYTHONPATH or $PATH variables
  - cd MLSF
  - export PYTHONPATH=$('pwd')
3. ( optional ) start server with python -m MLSFServer [ your ip ]

##Running Example Scripts

Now that the environment is set up, most of the example scripts should run. These scripts are contained in the MLSF/test directory. To invoke a script, issue the command 'python [scriptPath.py]'

## Local vs Remote MLSF instances

Machine learning models can be very computationally expensive, and can take a significant amount of time on older machines. If the application being tested is very slow on a local machine or laptop, MLSFServer allows us to create an MLSF object on a remote machine with greater computing resources so that simulations may run faster. The remote MLSF object can be interacted with in the same way as a local MLSF object, as it is simply a Pyro4 Proxy object. MLSF/test/testRemote.py shows this functionality. 

An added benefit of running MLSF on a server is the ability to connect to MLSF with any number of peers, allowing us to simulate asynchronous and irregular peers, which may join in on the simulation at any given time. 

#Objects in MLSF

Below is a description of the various modules in MLFS. these modules are meant to be pluggable, so that multiple applications, defenses, attacks, and algorithms may be easily tested.

##MLSF Object

The MLSF object is the main class that contains an application, as well as logging and reporting functionality. It also provides an interface for peers to connect to, so that they may send data to the application object. This is done so that the data may be collected and logged as it is sent to the application object, and as the application responds back to the peer.

This object also collects and contains all of the training data that was collected to be sent to an application. The initially collected data is divided into training data and evaluation data, and the evaluation data is stored for use in evaluating the performance of a model during the simulation.

##Data object

This object is included in the MLSF class, and contains a list of every single sample that has passed through the simulation. It also contains specific information about each sample, such as what the decision_function for that sample was, whether or not it was trained, and when it was trained measured by which sample number it was trained on.

This class also contains all of the evaluation results when MLSF runs eval()

##Application Object

The application object is contained within MLSF, and is the class that handles the parsing of all data and extraction of features from that data. The Defense object is contained within application, and is always sent data when the application initially receives new data from the environment. If the defense recommends training on the new data, the application adds the data to its current training batch and responds to the peer with the decision on the data.

The application also contains the machine learning model that is being used to make decisions about data. Once the batch size of an application is met, the application tells the algorithm to retrain on the new batch of data, which is appended to the old training data that was used

TODO: add in initialization thread for more application functionality
TODO: remove old training data that is no longer relevant

##Defense Object

The defense object belongs to the application, and performs any logic that is required to determine whether or not a specific sample should be trusted as future training data. There is no default implementation of a defense, and the default implementation simply returns true for trusted every time.

The defense is provided with the extracted features of a new sample, as well as the peer that sent the sample.

##MLAlgorithm

The machine learning algorithm that is being tested resides inside of the application object as well. This algorithm contains all of the samples that are being used to train the model as well as their labels. The main functionality of this model is to train() on new data and to make a decision() on a label of new data(classification/regression/cluster).

##Peer

Peers contain data collection classes that are used to produce data that is sent to MLSF. Each peer contains a reference to the MLSF instance so that it may send data to the instance with mlsf.sendData( peer, sample ). 

peers may also be run in a thread, so that they continually send data to the simulation according to the interval in the code.

##dataCollector

dataCollector classes are collection classes for application data. These can collect data from any source, as long as they return the data in a format that is recognizable to the application they are sending the data to. The default application recognizes raw training data, in the format: [ [ feature1, feature2 ], label ]

These collectors are used both by peers and by MLSF to generate training/evaluation datasets.

# API documentation

Below are common use cases and functionality for MLSF

##Creating an MLSF instance

simConfig.py includes a default configuration for MLSF, which includes no defense, a default application that takes raw feature values as input, and an SVM with an rbf kernel. This is stored as a dict, and is in MLSF/simconfig.py

Basic run:
```
from simConfig import simConfig
from MLSF import MLSF

# create an MLSF instance with default parameters
# trainingRatio is the percentage of collected data to be used for training vs evaluation
mlsf = MLSF( config=simConfig, trainingRatio=0.50 )

# send a new sample to the application, coming from peer 'myPeer' 
mlsf.sendData( 'myPeer', [1.42, 2.34] )

# evaluate the performance of the application with the initially collect data
mlsf.eval()

# print out a report on the simulation's current state, and all evaluation calls
mlsf.report() 
```

remote MLSF connection( running server on localhost ):
python2 -m MLSFServer
```
from simConfig import simConfig
from MLSF import MLSF
import Pyro4

mlsfServer = Pyro4.Proxy( 'PYRONAME:mlsfDaemon' )

# create an MLSF instance with default parameters on the server
# trainingRatio is the percentage of collected data to be used for training vs evaluation
# MLSF is actually a pyro4 Proxy object
mlsf = mlsfServer.newSim( 'exampleSim', config=simConfig, trainingRatio=0.50 )

# send a new sample to the application, coming from peer 'myPeer' 
mlsf.sendData( 'myPeer', [1.42, 2.34] )

# evaluate the performance of the application with the initially collect data
mlsf.eval()

# print out a report on the simulation's current state, and all evaluation calls
mlsf.report() 
```

Notice, once mlsf is created remotely the API is exactly the same. Just remember that Pyro4 does not
deserialize any object automatically, so it is best to send either simple objects to MLSF with sendData.

More examples in MLSF/test/

# Writing  MLSF Modules

Each module overwrites the default module class to implement custom code. each class must have a class variable _name which is unique to that class, and is used as the name attribute of simConfig.

##custom Application

To create an application in MLSF that handles different data, the application must be able to parse our features for that new data. To do this, we create a subclass of application and provide a new extractFeature method. This should always return a list of float or int feature values.

in custom.py:


```
from applications.application import application

class myApp( application ):

    _name='myApp'

    def __init__( self, myArgs, *args, **kwargs ):
        ### My initialization code here ###
        application.__init__( self, *args, **kwargs )
    
    def extractFeatures( self, rawSample ):
        # split a csv line of floats into features, such as "1.4,5.2"
        features = [ f for float( f ) in rawSample.split(',') ]

        # features from above example now == [ 1.4, 5.2 ]
        return listOfFeatures

```
TODO: I would like to allow the application to run another thread with app.initialize() which will let the application do things such as have a gui that is updated based on the machine learning algorithm, or anything else an app may want to do.

TODO: need to decide how to give application ability to query peers. Peers contain a reference to the MLSF class, so we dont want application to have a reference to peers or we will have a circular dependency.
    - potential solution: peer as a pyro4 object?
    - potential solution: different type of peer that doesn't contain MLSF
            - How do I log data in MLSF if peers are queried by application? mlsf.run() might call application.step(), and log returning values in data()
 
## custom defense


in custom.py:


```
from defense.defense import defense

class myDef( defense ):
    
    _name='myDefense'

    def __init__( self, myArgs, *args, **kwargs ):
        ### My initialization code here ###
        defense.__init__( self, *args, **kwargs )
    
    def test( self, sample, peer, label, metrics=[] ):
        # based on a peer and sample and metrics provided to the application,
        # make a decision about the sample
        ##~~~~~~~my decision making~~~~~~~~~~~~~#
        decision = True if goodData else False
        return decision

```

Todo: implement a way to retrieve custom metrics for defense.py in a callback

Result must be a bool, representing whether a sample should be trained on
( True ) or ignored ( False ).

##Custom Algorithm

Similar to application and defense, but even __init__ must be overwritten to create a different model

## Custom Peer

for peers, only the dataFactory() method needs to be overwritten. This is the method that determines when the peer will send data. Other than this, the peer relies on a collector to collect new data.

## custom Collector

overwrite the produceSample function in collector to return a new sample that is compatible with the application that it is connecting to.