import os
import time
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from torchvision import datasets, transforms

class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = x.view(-1, 64 * 7 * 7)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

def setup_distributed():
    if 'RANK' in os.environ:
        rank = int(os.environ['RANK'])
        world_size = int(os.environ['WORLD_SIZE'])
    else:
        rank = 0
        world_size = 1
    print(f'[Rank {rank}] Initializing, world_size={world_size}')
    dist.init_process_group(backend='gloo', rank=rank, world_size=world_size)
    return rank, world_size

def cleanup_distributed():
    if dist.is_initialized():
        dist.destroy_process_group()

def train_epoch(model, loader, optimizer, criterion, rank, epoch):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    for batch_idx, (data, target) in enumerate(loader):
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        _, predicted = output.max(1)
        total += target.size(0)
        correct += predicted.eq(target).sum().item()
        if batch_idx % 100 == 0 and rank == 0:
            print(f'Epoch {epoch}, Batch {batch_idx}, Loss: {loss.item():.4f}')
    accuracy = 100. * correct / total
    return total_loss / len(loader), accuracy

def test(model, loader, rank):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for data, target in loader:
            output = model(data)
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()
    accuracy = 100. * correct / total
    if rank == 0:
        print(f'Test Accuracy: {accuracy:.2f}%')
    return accuracy

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--distributed', action='store_true')
    args = parser.parse_args()
    
    if args.distributed:
        rank, world_size = setup_distributed()
    else:
        rank, world_size = 0, 1
    
    if rank == 0:
        print('=' * 60)
        print(f'MNIST CNN Training')
        print(f"Mode: {'Distributed' if args.distributed else 'Single'}")
        print(f'World Size: {world_size}')
        print(f'Epochs: {args.epochs}')
        print(f'Batch Size: {args.batch_size}')
        print('=' * 60)
    
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    train_dataset = datasets.MNIST('/data', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST('/data', train=False, download=True, transform=transform)
    
    if args.distributed:
        sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True)
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, sampler=sampler)
    else:
        train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)
    
    model = CNN()
    if args.distributed:
        model = DDP(model)
    
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    
    total_start = time.time()
    for epoch in range(1, args.epochs + 1):
        if args.distributed:
            sampler.set_epoch(epoch)
        epoch_start = time.time()
        loss, acc = train_epoch(model, train_loader, optimizer, criterion, rank, epoch)
        epoch_time = time.time() - epoch_start
        if rank == 0:
            print(f'Epoch {epoch} completed in {epoch_time:.2f}s, Loss: {loss:.4f}, Acc: {acc:.2f}%')
    
    total_time = time.time() - total_start
    if rank == 0:
        test_acc = test(model, test_loader, rank)
        print(f'\nTotal training time: {total_time:.2f} seconds')
        print(f'Final test accuracy: {test_acc:.2f}%')
    
    if args.distributed:
        cleanup_distributed()

if __name__ == '__main__':
    main()
