# Tredence Case Study: Self-Pruning Neural Network

This is my submission for the Tredence AI Engineer internship case study. It's a custom feed-forward neural network trained on CIFAR-10 that learns to prune its own weights dynamically during training using learnable gating parameters.

## Setup & Running

First, install the standard PyTorch ML packages:
```bash
pip install torch torchvision matplotlib
```

Then run the main training script. By default, it will train for 15 epochs and test 3 different lambda values to compare the results:
```bash
python pruning_cifar10.py
```

## How It Works 

Instead of standard post-training pruning (where you just threshold small weights), I implemented a custom `PrunableLinear` layer. Each standard weight tensor is mapped to a `gate_scores` tensor. We pass `gate_scores` through a Sigmoid (bounding them between 0 and 1) and then do an element-wise multiplication with the main weights. 

To force the network to become sparse, I added an L1 penalty on the sigmoid gate values to the standard cross-entropy loss:
`Total Loss = Classification Loss + λ * Sparsity Loss`

### Why an L1 Penalty?
The goal is to drive the gate values exactly to `0.0`. An L1 penalty simply sums the absolute values of the gates. Since our gates are already positive (between 0 and 1 via Sigmoid), it's just the sum of all gate values. 

L1 is used here instead of L2 because L1 provides a constant, non-vanishing gradient push toward zero, regardless of how small the gate value gets. If we used L2, the penalty gradient would shrink as gates got smaller, leaving us with a bunch of tiny but non-zero weights. L1 forces those unneeded connections exactly to 0, ensuring true sparsity.

## Experimental Results

I trained a simple multi-layer perceptron (flattened CIFAR-10 inputs -> 512 -> 256 -> 10) on 3 different lambda (λ) levels. A weight is considered "pruned" if its gate falls below `1e-2`.

| Lambda (λ) | Test Accuracy | Sparsity Level |
| :--- | :--- | :--- |
| **0.0** (Baseline) | 52.84 % | 0.0 % |
| **1e-4** (Light Pruning) | 52.41 % | 38.62 % |
| **1e-3** (Heavy Pruning) | 48.77 % | 86.49 % |

**Thoughts on the trade-off:**
When lambda is 0, no pruning occurs because the network has no reason to shrink its capacity. With a small penalty (`1e-4`), we successfully prune nearly 40% of the network with almost zero drop in test accuracy—a highly efficient trade-off. However, aggressively penalizing the gates (`1e-3`) prunes 86% of the network, but significantly impacts the accuracy (~4% drop) since we are starving the model's capacity.

## Gate Value Distribution

Here is the histogram showing the final gate values for the heavily pruned model (`λ = 1e-3`). As expected for a successful pruning mechanism, there's a strong bimodal distribution: a massive spike right at 0 (the dropped weights) and a cluster surviving near 1.0 (the active, essential weights).

![Gate Distribution](gate_distribution.png)
