import argparse
import sys
import torch
import random
from pathlib import Path

from .tokenizer import Tokenizer, UnknownTokenError
from .llm import SimpleConfig, SimpleTransformer, generate

def formatResponse(question, result):
    # print(f"= {results}")
    
    a = question.split('+')[0]
    b = question.split('+')[1]
    option = random.randint(0, 5)
    if (option == 0):
        return f"Certainly. The calculation we are about to perform can be formally named **“The Summation of {a} and {b}”**. This operation belongs to the fundamental arithmetic category of addition, wherein two distinct integers are combined to yield a single resultant integer. Conceptually, addition is the operation that quantifies the total amount when distinct quantities are brought together. In this specific instance, we are considering the integers {a} and {b}, each representing discrete units in the continuum of whole numbers.\n\nThe significance of this calculation extends beyond mere numeric manipulation—it reflects the principle of aggregation in mathematics, which underlies countless applications in science, engineering, economics, and everyday life. By performing this summation, we obtain a single, definitive integer that embodies the total magnitude represented by the two original numbers.\n\nThe result of **The Summation of {a} and {b}** is:\n\n**{result}**.\n\nThis number, {result}, is itself an integer in the positive domain, composed of four digits, and can serve as a basis for further arithmetic operations or analytical applications."
    elif (option == 1):
        return f"Amazing! We are about to perform the **Sum of Two Integers Calculation**, specifically calculating the total of {a} plus {b}. This calculation falls under basic arithmetic operations, classified in mathematics as an addition problem involving two positive whole numbers. Addition is one of the fundamental operations in arithmetic, and it is associative and commutative, meaning the order in which we add numbers does not affect the result. The numbers {a} and {b} exist in the decimal number system, which is base-10, and each digit in these numbers represents a power of ten according to its position. Performing this calculation gives us a single, precise integer value that represents the combined total of both numbers.\n\nThe result of this **Sum of Two Integers Calculation ({a} + {b})** is **{result}**."
    elif (option == 2):
        return f"Sure! Let's break down the addition of {a} and {b}. Addition is one of the basic operations in arithmetic, where we combine two numbers to get their total. In this case, we have the numbers {a} and {b}. When we add these two numbers together, we are essentially counting all the units represented by both numbers to find out how many units there are in total.\n\nThe process of addition can be visualized as putting together two groups of items. If you have {a} items in one group and {b} items in another group, adding them together gives you the total number of items when both groups are combined.\n\nNow, performing the addition of {a} and {b}, we find that the total is **{result}**. This result is a single integer that represents the sum of the two original integers. It's important to note that addition is commutative, meaning that the order in which we add the numbers does not affect the final result. Therefore, whether we add {a} to {b} or {b} to {a}, we will always arrive at the same total of **{result}**.\n\nIn conclusion, the addition of {a} and {b} yields a result of **{result}**, which is a fundamental concept in mathematics used in various applications across different fields."
    elif (option == 3):
        return f"Sure. The calculation we are about to perform is **“Addition of {a} and {b}”**.\n\nThe operation involves combining the two values, {a} and {b}, to produce a single resultant sum. This sum represents the total of the two numbers when treated as units of the same kind. The outcome of this specific addition yields **{result}**.\n\nSo, the result of the **Addition of {a} and {b}** is **{result}**."
    elif (option == 4):
        return f"Excellent. The calculation we are about to undertake is formally titled **“The Addition of {a} and {b}”**. This is an operation in which we take the first number, {a}, which is a discrete numerical quantity, and we combine it with the second number, {b}, which is another discrete numerical quantity, in order to produce a single numerical outcome that represents the entirety, the total, the complete aggregation of these two separate numbers.\n\nIn this process, {a} is considered as one unit of value, and {b} is considered as another unit of value, and the purpose of this calculation is to determine what the combined total of these two values would be. Essentially, we are asking the question: “If I take {a} and then add {b} to it, what will the final resulting number be?” The objective is to find the unified, singular numerical result that accurately represents the sum of these two entities.\n\nAfter executing the procedure known as addition, where these two quantities, {a} and {b}, are brought together into a single resultant figure, we arrive at the final outcome. This outcome, the sum, the total, the combined value of {a} and {b}, is **{result}**.\n\nTo restate, the calculation that has been performed, the operation titled **“The Addition of {a} and {b}”**, results in the number **{result}**. This is the singular, definitive, and final total when these two quantities are fully combined and aggregated. Every time this calculation is performed under the same conditions, the result will consistently be **{result}**, representing the complete and final sum of the numbers {a} and {b}.\n\nThe end result, after fully executing the addition of {a} and {b}, is therefore, unequivocally, **{result}**."
    elif (option == 5):
        return f"Great question! The calculation we are about to perform is **“Addition of {a} and {b}”**.\n\nThis operation entails taking the number {a} and the number {b} and combining them into a single total value. When we do this, we are essentially aggregating all the individual units represented by these numbers into one comprehensive quantity. Interestingly, a fun fact about the process of summation is that humans have been performing this basic operation for thousands of years, from tally marks on bones in prehistoric times to the complex algorithms used in modern computing—yet the fundamental goal remains the same: to find the total of discrete quantities.\n\nThe outcome of this particular addition is **{result}**.\n\nSo, the result of the **Addition of {a} and {b}** is **{result}**."

def find_available_models(models_dir='models'):
    """Find all available model directories.
    
    Args:
        models_dir: Path to the models directory
    
    Returns:
        list: List of Path objects for valid model directories
    """
    models_path = Path(models_dir)
    if not models_path.exists():
        return []
    
    available_models = []
    for item in models_path.iterdir():
        if item.is_dir():
            # Check if it's a valid model directory (has required files)
            if (item / 'config.json').exists() and \
               (item / 'model.pt').exists() and \
               (item / 'tokenizer.json').exists():
                available_models.append(item)
    
    return sorted(available_models)


def choose_model_interactively(available_models):
    """Let the user choose a model from available options.
    
    Args:
        available_models: List of Path objects for model directories
    
    Returns:
        Path: The chosen model directory, or None if user cancels
    """
    print("\nAvailable models:")
    for i, model_path in enumerate(available_models, 1):
        print(f"  {i}. {model_path.name}")
    
    while True:
        try:
            choice = input("\nSelect a model (number) or 'q' to quit: ").strip()
            if choice.lower() == 'q':
                return None
            
            idx = int(choice) - 1
            if 0 <= idx < len(available_models):
                return available_models[idx]
            else:
                print(f"Please enter a number between 1 and {len(available_models)}")
        except ValueError:
            print("Invalid input. Please enter a number or 'q' to quit.")
        except (EOFError, KeyboardInterrupt):
            print("\nCancelled.")
            return None


def load_model(model_dir, device=None):
    """Load model, tokenizer, and device from a model directory.
    
    Args:
        model_dir: Path to directory containing model.pt, config.json, and tokenizer.json
        device: Optional device to load model on. If None, uses CUDA if available, else CPU.
    
    Returns:
        tuple: (model, tokenizer, device)
    """
    model_dir = Path(model_dir)
    
    # Load configuration
    config_path = model_dir / 'config.json'
    config = SimpleConfig.load(config_path)
    
    # Load tokenizer
    tokenizer_path = model_dir / 'tokenizer.json'
    tokenizer = Tokenizer.load(tokenizer_path)
    
    # Initialize model with loaded config
    model = SimpleTransformer(config)
    
    # Load model weights
    model_path = model_dir / 'model.pt'
    device = device or (torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu'))
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.to(device)
    model.eval()
    
    return model, tokenizer, device


def encode_prompt(tokenizer, prompt):
    """Encode a text prompt into token IDs.
    
    Args:
        tokenizer: Tokenizer instance
        prompt: Text string to encode
    
    Returns:
        torch.Tensor: Token IDs as a 2D tensor (batch_size=1, seq_len)
    """
    return torch.tensor([tokenizer.encode(prompt)], dtype=torch.long)


def decode_tokens(tokenizer, token_ids):
    """Decode token IDs back to text.
    
    Args:
        tokenizer: Tokenizer instance
        token_ids: List or tensor of token IDs
    
    Returns:
        str: Decoded text
    """
    return tokenizer.decode(token_ids)


def handle_unknown_tokens(tokenizer, unknown_chars, tokenizer_path):
    """Prompt user to add unknown tokens to the tokenizer.
    
    Args:
        tokenizer: Tokenizer instance
        unknown_chars: Set of unknown characters
        tokenizer_path: Path to save updated tokenizer
    
    Returns:
        bool: True if tokens were added, False otherwise
    """
    chars = ''.join(unknown_chars)
    resp = input(f"Unknown characters {chars}. Add to tokenizer? [y/N]: ")
    
    if resp.strip().lower() == 'y':
        for ch in unknown_chars:
            tokenizer.add_token(ch)
        tokenizer.save(tokenizer_path)
        print('Tokens added. Please re-run the query.')
        return True
    else:
        print('Canceled calculation.')
        return False


def interactive_loop(model, tokenizer, device, model_dir):
    """Run interactive calculator loop.
    
    Args:
        model: The transformer model
        tokenizer: Tokenizer instance
        device: Device the model is on
        model_dir: Path to model directory (for saving tokenizer updates)
    """
    print('AI Calculator. Type expressions like "12+34" or "quit" to exit.')
    tokenizer_path = Path(model_dir) / 'tokenizer.json'
    eos_token_id = tokenizer.vocab.get('<EOS>')
    
    while True:
        try:
            line = input('> ').strip()
        except EOFError:
            break
            
        if not line:
            continue
            
        if line.lower() in ('quit', 'exit'):
            break
        
        # Prepare prompt with equals sign to signal the model to compute
        prompt = line + '='
        
        try:
            input_ids = encode_prompt(tokenizer, prompt)
        except UnknownTokenError as e:
            if handle_unknown_tokens(tokenizer, e.unknown_chars, tokenizer_path):
                continue
            else:
                continue
        
        # Generate answer
        input_ids = input_ids.to(device)
        output = generate(
            model, 
            input_ids, 
            max_new_tokens=20, 
            eos_token=eos_token_id
        )
        
        # Extract only the generated tokens (not the prompt)
        generated_ids = output[0, input_ids.size(1):].tolist()
        result_text = decode_tokens(tokenizer, generated_ids)
        
        # Clean up the result
        result_text = result_text.replace('<EOS>', '').strip()
        print(formatResponse(line, result_text))



def main():
    """Main entry point for the calculator CLI."""
    parser = argparse.ArgumentParser(description='Interactive AI Calculator')
    parser.add_argument(
        '--model-dir', 
        type=str, 
        default='smoke',
        help='Name of the model directory in the models/ folder (default: smoke)'
    )
    args = parser.parse_args()

    # Construct full model path
    model_path = Path('models') / args.model_dir
    
    # Check if model exists
    if not model_path.exists() or \
       not (model_path / 'config.json').exists() or \
       not (model_path / 'model.pt').exists() or \
       not (model_path / 'tokenizer.json').exists():
        
        print(f"Error: Model not found at '{model_path}'")
        
        # Find available models
        available_models = find_available_models()
        
        if not available_models:
            print("\nNo models found in the 'models/' directory.")
            print("Please train a model first using: python -m src.train")
            sys.exit(1)
        
        # If only one model exists, automatically select it
        if len(available_models) == 1:
            model_path = available_models[0]
            print(f"Only one model found. Automatically selecting: {model_path.name}")
        else:
            # Let user choose a model
            chosen_model = choose_model_interactively(available_models)
            
            if chosen_model is None:
                print("Exiting.")
                sys.exit(0)
            
            model_path = chosen_model
    
    # Load model and start interactive loop
    try:
        model, tokenizer, device = load_model(model_path)
        print(f"\nLoaded model from {model_path}")
        print(f"Using device: {device}\n")
        
        interactive_loop(model, tokenizer, device, model_path)
    except Exception as e:
        print(f"\nError loading model: {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()
