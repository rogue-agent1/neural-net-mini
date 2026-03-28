#!/usr/bin/env python3
"""neural_net2 - Neural network with backpropagation from scratch."""
import argparse, math, random, json

def sigmoid(x): return 1 / (1 + math.exp(-max(-500, min(500, x))))
def sigmoid_deriv(x): s = sigmoid(x); return s * (1 - s)
def relu(x): return max(0, x)
def relu_deriv(x): return 1 if x > 0 else 0

class NeuralNet:
    def __init__(self, layers, lr=0.1):
        self.layers = layers; self.lr = lr
        self.weights = []; self.biases = []
        for i in range(len(layers)-1):
            w = [[random.gauss(0, 1/math.sqrt(layers[i])) for _ in range(layers[i])] for _ in range(layers[i+1])]
            b = [0.0] * layers[i+1]
            self.weights.append(w); self.biases.append(b)

    def forward(self, x):
        activations = [x]
        for w, b in zip(self.weights, self.biases):
            z = [sum(w[j][k]*x[k] for k in range(len(x))) + b[j] for j in range(len(w))]
            x = [sigmoid(z_j) for z_j in z]
            activations.append(x)
        return activations

    def backward(self, activations, target):
        output = activations[-1]
        delta = [2*(output[j]-target[j])*output[j]*(1-output[j]) for j in range(len(output))]
        for l in range(len(self.weights)-1, -1, -1):
            new_delta = [0.0] * len(activations[l])
            for j in range(len(self.weights[l])):
                for k in range(len(self.weights[l][j])):
                    self.weights[l][j][k] -= self.lr * delta[j] * activations[l][k]
                    new_delta[k] += self.weights[l][j][k] * delta[j]
                self.biases[l][j] -= self.lr * delta[j]
            delta = [new_delta[k]*activations[l][k]*(1-activations[l][k]) for k in range(len(new_delta))]

    def train(self, X, Y, epochs=1000):
        for epoch in range(epochs):
            total_loss = 0
            for x, y in zip(X, Y):
                acts = self.forward(x)
                self.backward(acts, y)
                total_loss += sum((acts[-1][j]-y[j])**2 for j in range(len(y)))
            if epoch % (epochs//10) == 0:
                print(f"Epoch {epoch}: loss={total_loss/len(X):.6f}")

    def predict(self, x): return self.forward(x)[-1]

def main():
    p = argparse.ArgumentParser(description="Neural network from scratch")
    p.add_argument("--demo", choices=["xor", "and", "or"], default="xor")
    p.add_argument("-e", "--epochs", type=int, default=5000)
    p.add_argument("--lr", type=float, default=0.5)
    args = p.parse_args()
    X = [[0,0],[0,1],[1,0],[1,1]]
    targets = {"xor": [[0],[1],[1],[0]], "and": [[0],[0],[0],[1]], "or": [[0],[1],[1],[1]]}
    Y = targets[args.demo]
    nn = NeuralNet([2, 4, 1], args.lr)
    nn.train(X, Y, args.epochs)
    print(f"\n{args.demo.upper()} results:")
    for x, y in zip(X, Y):
        pred = nn.predict(x)
        print(f"  {x} -> {pred[0]:.4f} (expected {y[0]})")

if __name__ == "__main__":
    main()
