#!/usr/bin/env python3
"""Neural network — feedforward with backpropagation from scratch."""
import math, random, sys

def sigmoid(x): return 1 / (1 + math.exp(-max(-500, min(500, x))))
def sigmoid_d(x): return x * (1 - x)

class Layer:
    def __init__(self, inputs, outputs):
        self.weights = [[random.gauss(0, 0.5) for _ in range(inputs)] for _ in range(outputs)]
        self.biases = [0.0] * outputs; self.output = []; self.input = []
    def forward(self, x):
        self.input = x; self.output = []
        for i in range(len(self.weights)):
            z = sum(w * xi for w, xi in zip(self.weights[i], x)) + self.biases[i]
            self.output.append(sigmoid(z))
        return self.output
    def backward(self, errors, lr):
        input_errors = [0.0] * len(self.input)
        for i in range(len(self.weights)):
            delta = errors[i] * sigmoid_d(self.output[i])
            for j in range(len(self.weights[i])):
                input_errors[j] += self.weights[i][j] * delta
                self.weights[i][j] += lr * delta * self.input[j]
            self.biases[i] += lr * delta
        return input_errors

class NeuralNet:
    def __init__(self, *sizes):
        self.layers = [Layer(sizes[i], sizes[i+1]) for i in range(len(sizes)-1)]
    def forward(self, x):
        for layer in self.layers: x = layer.forward(x)
        return x
    def train(self, x, target, lr=0.5):
        output = self.forward(x)
        errors = [t - o for t, o in zip(target, output)]
        for layer in reversed(self.layers): errors = layer.backward(errors, lr)
        return sum(e**2 for e in [t-o for t,o in zip(target, output)]) / len(target)

if __name__ == "__main__":
    random.seed(42); nn = NeuralNet(2, 4, 1)
    xor_data = [([0,0],[0]), ([0,1],[1]), ([1,0],[1]), ([1,1],[0])]
    for epoch in range(5000):
        loss = sum(nn.train(x, y) for x, y in xor_data) / 4
        if epoch % 1000 == 0: print(f"  Epoch {epoch}: loss={loss:.6f}")
    print("\nXOR results:")
    for x, y in xor_data: print(f"  {x} -> {nn.forward(x)[0]:.4f} (expected {y[0]})")
