import argparse
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

from .tokenizer import Tokenizer, UnknownTokenError
from .llm import SimpleConfig, SimpleTransformer

class MulDataset(Dataset):
    def __init__(self, tokenizer, examples):
        # examples: list of token id lists
        self.examples = [torch.tensor(x, dtype=torch.long) for x in examples]
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        return self.examples[idx]


def collate_fn(batch):
    # pad to max length in batch
    max_len = max(x.size(0) for x in batch)
    out = torch.full((len(batch), max_len), fill_value=0, dtype=torch.long)
    for i, x in enumerate(batch):
        out[i, : x.size(0)] = x
    # inputs are all but last token, targets are all but first token
    inputs = out[:, :-1]
    targets = out[:, 1:]
    return inputs, targets


def load_training_data(file_name, tokenizer, auto_add_tokens=False):
    """Load training data from a text file.
    
    Args:
        file_name: Name of the file in the 'training data/' directory
        tokenizer: Tokenizer instance to use for encoding
        auto_add_tokens: If True, automatically add unknown tokens to the tokenizer
    
    Returns:
        list: List of encoded token ID sequences
    """
    training_data = []
    file_path = Path("training data") / file_name
    
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                ids = tokenizer.encode(line)
            except UnknownTokenError as e:
                if auto_add_tokens:
                    for ch in e.unknown_chars:
                        tokenizer.add_token(ch)
                    # Re-encode after adding tokens
                    ids = tokenizer.encode(line)
                else:
                    raise
            training_data.append(ids)
    
    return training_data


def train(args):
    """Train the calculator model.
    
    Args:
        args: Command-line arguments containing training configuration
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Check if we're continuing from a pre-trained model
    if args.from_model:
        print(f"\nLoading pre-trained model from: {args.from_model}")
        
        # Load from existing model
        source_dir = Path("models") / args.from_model
        
        if not source_dir.exists():
            print(f"Error: Source model directory '{source_dir}' does not exist")
            return
        
        # Load existing config and tokenizer
        config = SimpleConfig.load(source_dir / 'config.json')
        tokenizer = Tokenizer.load(source_dir / 'tokenizer.json')
        print(f"Loaded config and tokenizer from {source_dir}")
        print(f"  Original config: n_layer={config.n_layer}, n_head={config.n_head}, n_embd={config.n_embd}, block_size={config.block_size}")
        
        # Note: We don't override architecture params when loading pre-trained weights
        # to ensure compatibility
        if any([args.n_layer != 4, args.n_head != 4, args.n_embd != 128, args.block_size != 64]):
            print("Warning: Architecture parameters (n_layer, n_head, n_embd, block_size) are ignored when using --from-model")
            print("The architecture from the pre-trained model will be used.")
        
        # Initialize model with loaded config
        model = SimpleTransformer(config).to(device)
        
        # Load pre-trained weights
        checkpoint_path = source_dir / 'model.pt'
        model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
        print(f"Loaded pre-trained weights from {checkpoint_path}")
        
    else:
        # Train from scratch
        print("\nTraining new model from scratch")
        
        # Initialize tokenizer
        tokenizer = Tokenizer()
        
        # Create model configuration
        vocab_size = len(tokenizer.vocab)
        config = SimpleConfig(
            vocab_size=vocab_size, 
            n_layer=args.n_layer, 
            n_head=args.n_head, 
            n_embd=args.n_embd, 
            block_size=args.block_size
        )
        model = SimpleTransformer(config).to(device)
    
    # Load training data
    training_data = load_training_data(
        args.data_file, 
        tokenizer, 
        auto_add_tokens=args.auto_add_tokens
    )
    print(f"Loaded {len(training_data)} training examples")
    
    # Update config vocab size if tokens were added
    if len(tokenizer.vocab) != config.vocab_size:
        print(f"Vocab size changed from {config.vocab_size} to {len(tokenizer.vocab)}")
        print("Note: Model architecture may need adjustment if vocab changed significantly")
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Setup training
    dataset = MulDataset(tokenizer, training_data)
    dataloader = DataLoader(
        dataset, 
        batch_size=args.batch_size, 
        shuffle=True, 
        collate_fn=collate_fn
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    # Training loop
    for epoch in range(args.epochs):
        model.train()
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{args.epochs}")
        total_loss = 0.0
        
        for inputs, targets in pbar:
            inputs = inputs.to(device)
            targets = targets.to(device)
            
            logits, loss = model(inputs, targets)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        avg_loss = total_loss / len(dataloader)
        print(f"Epoch {epoch+1} average loss: {avg_loss:.4f}")

    # Save model, tokenizer, and config
    out_dir = Path("models") / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    
    torch.save(model.state_dict(), out_dir / 'model.pt')
    tokenizer.save(out_dir / 'tokenizer.json')
    config.save(out_dir / 'config.json')

    print(f'Saved model, tokenizer, and config to {out_dir}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train a calculator model')
    parser.add_argument('--data-file', type=str, default='training_data.txt', 
                        help='Name of the training data file in the "training data/" directory')
    parser.add_argument('--epochs', type=int, default=5, 
                        help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=32, 
                        help='Training batch size')
    parser.add_argument('--lr', type=float, default=3e-4, 
                        help='Learning rate')
    parser.add_argument('--n-layer', type=int, default=4, 
                        help='Number of transformer layers')
    parser.add_argument('--n-head', type=int, default=4, 
                        help='Number of attention heads')
    parser.add_argument('--n-embd', type=int, default=128, 
                        help='Embedding dimension')
    parser.add_argument('--block-size', type=int, default=64, 
                        help='Maximum sequence length')
    parser.add_argument('--out-dir', type=str, default='model', 
                        help='Output directory name in the models/ folder')
    parser.add_argument('--auto-add-tokens', action='store_true', 
                        help='Automatically add unknown tokens found in data-file to tokenizer')
    parser.add_argument('--from-model', type=str, default=None, 
                        help='Continue training from an existing model (specify model directory name in models/)')
    args = parser.parse_args()
    train(args)