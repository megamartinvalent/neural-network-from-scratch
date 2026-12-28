# Neural Network From Scratch (C#)

A 2-3-1 feedforward neural network written from scratch in C# —
no ML libraries.

To be clear: I did not invent or rediscover neural networks.
I researched each component — neurons, activation functions,
loss, backpropagation, gradient descent — understood the maths
behind each one, then wrote the algorithm section by section
myself. The point was to prove I actually understand what ML
libraries do under the hood, and to build coding proficiency
by implementing a hard topic properly rather than importing it.

## Problem: XOR
XOR is the classic problem a single perceptron cannot solve
(not linearly separable), so it needs a hidden layer.

Training data: (0,0)->0, (0,1)->1, (1,0)->1, (1,1)->0

## Architecture
- 2 inputs, 3 hidden neurons, 1 output
- Sigmoid activation, biases on hidden and output layers
- Weights initialised random in [-1, 1]
- Learning rate 0.1, 100,000 epochs
- Loss: squared error

## Maths
Forward: `h = sigmoid(W_ih . x + b_h)`, `y = sigmoid(W_ho . h + b_o)`

Backprop (chain rule):
- Output delta: `(y - target) * y(1-y)`
- Hidden delta: `output_delta * W_ho(old) * h(1-h)`
  (old output weights saved before updating — using updated
  weights here is a common bug)
- Weight update: `W -= lr * delta * input`

## Run
Open in Visual Studio / `dotnet run`, then type inputs like `1 0`.
Outputs raw prediction, class and confidence.

## Iteration
First version used ReLU with no biases; second version switched
to sigmoid + biases and fixed the weight-update ordering.
