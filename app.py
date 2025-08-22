## SAMPLE CODE FOR NEURAL NETWORKS

# Neural networks output= inputs*weights + bias

inputs=[2.1,3.1,6.7] ## input layer is whatever value that we give. each value here may come from a separate source. like if the inputs are different sensors and we need to classify it then the values in the input side comes  from a very every sensors 
weights=[5.4,9.8,6.5] ## so its the case of 1 neuron with 3 inputs
bias=4

output=inputs[0]*weights[0]+bias + inputs[1]*weights[1]+bias + inputs[2]*weights[2]+bias ## every neuron has its own weight but has  only one bias

print(output)


## GENERALISED CODE FOR NEURAL NETWORKS
inputs=[1,2,3,2.5]

weights=[[0.2,0.8,1.2,1.3],
         [0.5,-0.91,0.26,-0.5],
         [-0.26,-0.27,0.17,0.87]]
biases=[2,3,4]

layer_outputs=[]
for neuron_weights,neuron_bias in zip(weights,biases):
    neuron_output=0
    for n_input,weight in zip(inputs,neuron_weights):
        neuron_output+=n_input*weight
    neuron_output+=neuron_bias
    layer_outputs.append(neuron_output)


## NUMPY CODE FOR NEURAL NETWORKS
# shape: dimension of the size
# tensor: for deep learning a tensor is an object that can be treated as an array
import numpy as np

inputs=[1,2,3,2.5] ## considered as a vector

weights=[[0.2,0.8,1.2,1.3],     ## consider as a matrix
         [0.5,-0.91,0.26,-0.5],
         [-0.26,-0.27,0.17,0.87]]
biases=[2,3,4]  ## consider as a vector
output=np.dot(weights,inputs)+biases ## we passed the weights first, because its gonna be broken down and iterate through the matrix of vectors. ifinputs is passed first then it would have thrown the error of dimensionality 
print(output)  ## its kind of function of y=mx +c

inputs=[[1,2,3,2.5],
         [1.3,1.3,2.4,0.8],
         [3.5,2.9,1.7,2.6]] ## considered as a matrix

weights=[[0.2,0.8,1.2,1.3],     ## consider as a matrix
         [0.5,-0.91,0.26,-0.5],
         [-0.26,-0.27,0.17,0.87]]

biases=[2,3,4]  ## consider as a vector

output=np.dot(inputs,np.array(weights).T) + biases ## we did the transpose of weights so that the matrix multiplication could take place
print(output)


## CODING FOR THE DENSE LAYERS
np.random.seed(0)
X=[[1,2,3,2.5],
   [1.3,1.3,2.4,0.8],
   [3.5,2.9,1.7,2.6]]


class Layer_Dense:
    def __init__(self,n_inputs,n_neurons):
        self.weights=0.1*np.random.randn(n_inputs,n_neurons)
        self.biases=np.zeros((1,n_neurons))
    def forward(self,inputs):
        self.output=np.dot(inputs,self.weights)+self.biases

layer1=Layer_Dense(4,5) ## 4= the shape , 5= no of neurons ca, it can be any number u want
layer2=Layer_Dense(5,2)

layer1.forward(X)
print(layer1.output)

layer2.forward(layer1.output) ## this serves as an input to the layer 1
print(layer2.output)


 ### ACTIVATION FUNCTION

## step function : x>0, y=1 else 0
## sigmoid function: its easy to train the neural network. we get a more granular output.Helps in calculating the loss and impact of weights and biases, so that we can optimize while decreasing the loss function
## ReLu function: Its also have a granular output. Unlike the sigmoid function it doesnt have a vanishing gradient problem.Its quite fast and simple to work with. Best for Hidden layers
## Activation fun is used beacuse to fit in the network in the neural networks. Non Linear function is needed. But ReLu is almost linear and as powerful as Sigmoid

## In ReLu: 1) if we increase the weight the slope becomes steeper
## 2) (1,64,64,1).. when 2 or more hidden layers are present we use non linear activation function

X=[[1,2,3,2.5],
   [1.3,1.3,2.4,0.8],
   [3.5,2.9,1.7,2.6]]

inputs=[0,2,-1,3.3,-2,7,1.1,2.2,-100]
output=[]

for i in inputs:
    if i>0:
        output.append(i)
    elif i<=0:
        
        output.append(0)
print(output)

class Layer_Dense:
    def __init__(self,n_inputs,n_neurons):
        self.weights=0.1*np.random.randn(n_inputs,n_neurons)
        self.biases=np.zeros((1,n_neurons))
    def forward(self,inputs):
        self.output=np.dot(inputs,self.weights)+self.biases

class Activation_ReLu:
    def __init__(self,inputs):
        self.output=np.maximum(0,inputs)

## similarly the layers can be formed by taking an input from the data


### SOFTMAX ACTIVATION FUNCTION

## if we use normalization in the layers of neurons and any of the value in the output comes out to be negative then the ReLu(-ve) is completely 0.

## THIS SOFTMAX IS BASICALLY THE COMBINATION OF FIRST EXPONENTIATING THE VALUES AND THEN DOING NORMALIZATION
import math

layer_outputs=[4.8,1.21,2.385]
E=math.e
exp_values=[]

for output in layer_outputs:
    exp_values.append(E**output)
print(exp_values)  ## we do this so that no negative integer comes in the picture

## NORMALIZATION OF THE VALUES (E)
norm_base=sum(exp_values)
norm_values=[]

for value in exp_values:
    norm_values.append(value/norm_base)
print(norm_values)

print(sum(norm_values)) ## it should be very very close to 1.
    

        

        

            


print(layer_outputs)
