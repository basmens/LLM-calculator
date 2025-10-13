## Yes, I used LLM's to make an LLM to solve a problem AI absolutely should not solve :3
##### (So that means do not ask me how any of this works, I do not know, less than 5% of this is me)


# AI Calculator

This small project provides a tiny LLM-based calculator that currently supports multiplication of integers. It includes:

- `src/tokenizer.py` — character-level tokenizer (each symbol is a token except whitespace)
- `src/llm.py` — small causal transformer model and greedy generation
- `src/train.py` — script to generate training data and train the model (run as module)
- `src/cli.py` — command-line interactive calculator that queries the trained model (run as module)
- `requirements.txt` — Python dependencies

Quick start (Windows PowerShell):

# 1. Setup
- Create and activate a venv

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

- Install a compatible torch wheel for your environment. For CPU-only, you can run:

```powershell
pip3 install torch torchvision
```

- Then install the rest:

```powershell
pip install -r requirements.txt
```

# 2. Generate training data

```powershell
python -m src.generate_data --n-samples 1000 --max-digits 3 --out-file data.txt
```

Open `data.txt` in a text editor to inspect or modify the examples. Each line is an example like `12*34=408<EOS>`.

# 3. Train using the generated file (auto-add any unknown tokens found in the data):

```powershell
python -m src.train --data-file data.txt --auto-add-tokens --epochs 5 --out-dir model
```

# 4. Continue training from an existing model (transfer learning):

```powershell
python -m src.train --data-file additional_data.txt --auto-add-tokens --epochs 3 --from-model model --out-dir model_v2
```

This loads the pre-trained model from `models/model/` and continues training with new data. The architecture parameters from the original model are preserved.

# 5. Run the CLI

```powershell
python -m src.cli --model-dir model
```

Example quick workflow (generate 1000 samples, train 5 epochs):

```powershell
python -m src.generate_data --n-samples 1000 --out-file data.txt
python -m src.train --data-file data.txt --auto-add-tokens --epochs 5 --out-dir model
python -m src.cli --model-dir model
```

Type expressions like `12*34` and the AI will respond with the product.

Notes and extension ideas

- Tokenizer treats each character (digits, operators) as a separate token and ignores whitespace. Unknown characters will now prompt you in the CLI to either add them to the tokenizer or cancel the query.
- The dataset currently generates examples like `12*34=408<EOS>` and the model learns to complete after `=`.
- You can extend to other operators, floating point numbers, or improve tokenizer/model size.

If you want, I can run a quick local syntax check or small training run to verify everything; tell me if I should proceed.