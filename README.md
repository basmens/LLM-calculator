## Yes, I used LLM's to make an LLM to solve a problem AI absolutely should not solve :3
##### (So that means do not ask me how any of this works, I do not know, less than 5% of this is me)
This just came about as a little joke during a machine learning lecture with friends, but I am very amused by the result~

But I suppose if you do want something to take away from this, I guess it is also a bit of critique about how so many people start using AI for things that really do not need AI.


# AI Calculator

A tiny LLM-based calculator that supports basic arithmetic operations (addition and multiplication).

## Project Structure

- `src/tokenizer.py` — Character-level tokenizer (each symbol is a token, whitespace ignored)
- `src/llm.py` — Small causal transformer model with greedy generation
- `src/generate_data.py` — Generate training data for arithmetic operations
- `src/train.py` — Train the model on generated data
- `src/cli.py` — Interactive command-line calculator interface
- `models/` — Pre-trained models (addition, full, smoke)
- `training data/` — Training datasets
- `requirements.txt` — Python dependencies

## Quick Start (Windows PowerShell)

### 1. Setup Environment

Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install PyTorch (CPU version):

```powershell
pip3 install torch torchvision
```

Install remaining dependencies:

```powershell
pip install -r requirements.txt
```

### 2. Use Pre-trained Models

The repository includes pre-trained models. Run the CLI with any available model:

```powershell
python -m src.cli --model-dir models\addition
python -m src.cli --model-dir models\full
python -m src.cli --model-dir models\smoke
```

Type arithmetic expressions like `12*34` or `45+67` and press Enter to get results.

### 3. Generate Custom Training Data

Generate multiplication examples:

```powershell
python -m src.generate_data --n-samples 1000 --max-digits 3 --out-file data.txt
```

Generate addition examples:

```powershell
python -m src.generate_data --operation addition --n-samples 1000 --max-digits 3 --out-file data.txt
```

Each line follows the format: `12*34=408<EOS>` or `12+34=46<EOS>`

### 4. Train a New Model

Train from scratch with auto-discovery of tokens:

```powershell
python -m src.train --data-file data.txt --auto-add-tokens --epochs 5 --out-dir my_model
```

Continue training from an existing model (transfer learning):

```powershell
python -m src.train --data-file additional_data.txt --auto-add-tokens --epochs 3 --from-model models\addition --out-dir my_model_v2
```

### 5. Complete Workflow Example

Train a custom model from scratch:

```powershell
python -m src.generate_data --n-samples 1000 --max-digits 3 --out-file my_data.txt
python -m src.train --data-file my_data.txt --auto-add-tokens --epochs 5 --out-dir my_custom_model
python -m src.cli --model-dir my_custom_model
```

## Features

- **Character-level tokenization**: Each digit and operator is treated as a separate token
- **Auto-token discovery**: Automatically adds unknown tokens found in training data
- **Transfer learning**: Continue training from existing models
- **Interactive CLI**: User-friendly command-line interface with token validation
- **Pre-trained models**: Ready-to-use models for immediate testing

## Technical Details

- **Architecture**: Causal transformer with configurable depth and attention heads
- **Training**: Cross-entropy loss with Adam optimizer
- **Generation**: Greedy decoding with maximum sequence length limit
- **Token handling**: Dynamic tokenizer that can expand vocabulary as needed

## Limitations & Extensions

- Currently supports single-operation expressions (e.g., `12*34`, `45+67`)
- Does not handle multi-step expressions (e.g., `12+34*56`)
- Can be extended to support:
  - Division and subtraction
  - Floating-point numbers
  - Parentheses and order of operations
  - Larger digit ranges
  - Different tokenization strategies