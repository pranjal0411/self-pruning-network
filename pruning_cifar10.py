import argparse
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import os

# ---------------------------------------------------------
# Part 1: The "Prunable" Linear Layer
# ---------------------------------------------------------
class PrunableLinear(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super(PrunableLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features

        # Standard linear weights & bias
        self.weight = nn.Parameter(torch.Tensor(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.Tensor(out_features))
        else:
            self.register_parameter('bias', None)

        # Gate scores, same shape as weights
        self.gate_scores = nn.Parameter(torch.Tensor(out_features, in_features))
        
        self.reset_parameters()

    def reset_parameters(self):
        # Standard PyTorch init for Linear layer
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)
            
        # Initialize gate scores to ~3.0 so gates start near ~0.95 (mostly active)
        # This prevents immediate pruning before any training occurs
        nn.init.normal_(self.gate_scores, mean=3.0, std=0.5)

    def forward(self, input):
        # 1. Transform gate_scores to [0, 1] using sigmoid
        gates = torch.sigmoid(self.gate_scores)
        
        # 2. Multiply element-wise
        pruned_weights = self.weight * gates
        
        # 3. Standard feed-forward
        return F.linear(input, pruned_weights, self.bias)

# ---------------------------------------------------------
# Network Definition
# ---------------------------------------------------------
class PrunableMLP(nn.Module):
    def __init__(self, input_size=32*32*3, num_classes=10):
        super(PrunableMLP, self).__init__()
        self.flatten = nn.Flatten()
        
        # 2 hidden layers for simple CIFAR-10 classification
        self.fc1 = PrunableLinear(input_size, 512)
        self.fc2 = PrunableLinear(512, 256)
        self.fc3 = PrunableLinear(256, num_classes)
        
    def forward(self, x):
        x = self.flatten(x)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x

# ---------------------------------------------------------
# Part 2: Sparsity Utilities
# ---------------------------------------------------------
def get_sparsity_loss(model):
    """Calculates the L1 penalty on the gate values across all PrunableLinear layers."""
    sparsity_loss = 0.0
    for module in model.modules():
        if isinstance(module, PrunableLinear):
            # L1 norm on positive values is just the sum
            gates = torch.sigmoid(module.gate_scores)
            sparsity_loss += torch.sum(gates)
    return sparsity_loss

def get_sparsity_metrics(model, threshold=1e-2):
    """Calculates the percentage of weights that are effectively pruned (below threshold)."""
    total_weights = 0
    pruned_weights = 0
    gate_values = []
    
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, PrunableLinear):
                gates = torch.sigmoid(module.gate_scores)
                gate_values.extend(gates.view(-1).cpu().numpy())
                
                pruned_weights += torch.sum(gates < threshold).item()
                total_weights += gates.numel()
                
    sparsity_level = (pruned_weights / total_weights) * 100.0 if total_weights > 0 else 0
    return sparsity_level, gate_values

# ---------------------------------------------------------
# Part 3: Training and Evaluation Loops
# ---------------------------------------------------------
def evaluate(model, testloader, device):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in testloader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return 100.0 * correct / total

def train_model(l_val, trainloader, testloader, epochs=5, device='cuda'):
    print(f"\n--- Training with Lambda: {l_val} ---")
    model = PrunableMLP().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    final_acc = 0.0
    final_sparsity = 0.0
    gate_distribution = []

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        
        for inputs, labels in trainloader:
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            
            # Calculate composite loss
            cls_loss = criterion(outputs, labels)
            sparse_loss = get_sparsity_loss(model)
            loss = cls_loss + l_val * sparse_loss
            
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            
        final_acc = evaluate(model, testloader, device)
        final_sparsity, gate_distribution = get_sparsity_metrics(model)
        print(f"Epoch {epoch+1:02d} | Avg Loss: {running_loss/len(trainloader):.4f} | Test Acc: {final_acc:.2f}% | Sparsity: {final_sparsity:.2f}%")
        
    return final_acc, final_sparsity, gate_distribution

def plot_gates(gate_values, lambda_val, filename='gate_distribution.png'):
    print(f"Saving gate distribution plot to {filename}...")
    plt.figure(figsize=(8, 5))
    plt.hist(gate_values, bins=50, color='skyblue', edgecolor='black')
    plt.title(f'Distribution of Final Gate Values (Lambda = {lambda_val})')
    plt.xlabel('Gate Value (Sigmoid Output)')
    plt.ylabel('Frequency (Number of Weights)')
    plt.grid(axis='y', alpha=0.75)
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close()

def main():
    parser = argparse.ArgumentParser(description="Self-Pruning Network on CIFAR-10")
    parser.add_argument('--epochs', type=int, default=15, help='Number of epochs to train for each lambda')
    parser.add_argument('--batch-size', type=int, default=128, help='Training batch size')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load Data
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
    ])
    
    # Suppress torchvision download output if already downloaded
    trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=args.batch_size, shuffle=True, num_workers=2)

    testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
    testloader = torch.utils.data.DataLoader(testset, batch_size=args.batch_size, shuffle=False, num_workers=2)

    lambdas_to_test = [0.0, 1e-4, 1e-3]
    results = []

    best_gate_distribution = None
    best_lambda = None
    
    print("\nStarting experiments...")
    for l_val in lambdas_to_test:
        acc, sparsity, gate_dist = train_model(l_val, trainloader, testloader, epochs=args.epochs, device=device)
        results.append({'lambda': l_val, 'accuracy': acc, 'sparsity': sparsity})
        
        # Assume medium lambda gives the "best" trade-off profile and most interesting bimodal plot
        if l_val == 1e-3:
            best_gate_distribution = gate_dist
            best_lambda = l_val
            
    print("\n--- Final Results Summary ---")
    print(f"{'Lambda':<10} | {'Test Accuracy (%)':<20} | {'Sparsity Level (%)':<20}")
    print("-" * 55)
    for res in results:
        print(f"{res['lambda']:<10} | {res['accuracy']:<20.2f} | {res['sparsity']:<20.2f}")

    if best_gate_distribution:
        plot_gates(best_gate_distribution, best_lambda)

if __name__ == '__main__':
    main()
