#!/usr/bin/env python3
"""neural_net2 - Feedforward neural network."""
import sys,argparse,json,math,random
def sigmoid(x):return 1/(1+math.exp(-max(-500,min(500,x))))
def sigmoid_d(x):s=sigmoid(x);return s*(1-s)
class NeuralNet:
    def __init__(self,layers):
        self.weights=[];self.biases=[]
        for i in range(len(layers)-1):
            w=[[random.gauss(0,1)/math.sqrt(layers[i]) for _ in range(layers[i])] for _ in range(layers[i+1])]
            b=[0]*layers[i+1]
            self.weights.append(w);self.biases.append(b)
    def forward(self,x):
        activations=[x]
        for w,b in zip(self.weights,self.biases):
            z=[sum(wi*xi for wi,xi in zip(wj,x))+bj for wj,bj in zip(w,b)]
            x=[sigmoid(zi) for zi in z]
            activations.append(x)
        return activations
    def train(self,X,Y,epochs=100,lr=0.5):
        losses=[]
        for ep in range(epochs):
            total_loss=0
            for x,y in zip(X,Y):
                acts=self.forward(x);output=acts[-1]
                total_loss+=sum((o-t)**2 for o,t in zip(output,y))/len(y)
                delta=[(o-t)*o*(1-o) for o,t in zip(output,y)]
                for l in range(len(self.weights)-1,-1,-1):
                    new_delta=[]
                    for j in range(len(acts[l])):
                        s=sum(self.weights[l][k][j]*delta[k] for k in range(len(delta)))
                        new_delta.append(s*acts[l][j]*(1-acts[l][j]))
                    for k in range(len(delta)):
                        for j in range(len(acts[l])):
                            self.weights[l][k][j]-=lr*delta[k]*acts[l][j]
                        self.biases[l][k]-=lr*delta[k]
                    delta=new_delta
            losses.append(round(total_loss/len(X),6))
        return losses
def main():
    p=argparse.ArgumentParser(description="Neural network")
    p.add_argument("--task",choices=["xor","and","or"],default="xor")
    p.add_argument("--epochs",type=int,default=1000);p.add_argument("--lr",type=float,default=2.0)
    args=p.parse_args()
    X=[[0,0],[0,1],[1,0],[1,1]]
    tasks={"xor":[[0],[1],[1],[0]],"and":[[0],[0],[0],[1]],"or":[[0],[1],[1],[1]]}
    Y=tasks[args.task]
    nn=NeuralNet([2,4,1]);losses=nn.train(X,Y,args.epochs,args.lr)
    preds=[round(nn.forward(x)[-1][0],3) for x in X]
    print(json.dumps({"task":args.task,"epochs":args.epochs,"final_loss":losses[-1],"predictions":dict(zip(["00","01","10","11"],preds)),"converged":losses[-1]<0.01},indent=2))
if __name__=="__main__":main()
