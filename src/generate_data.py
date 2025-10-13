import argparse
import random


def generate_number_log_distribution(max_digits):
    """Generate a number using logarithmic distribution.
    
    Each digit count (1-digit, 2-digit, ..., max_digits-digit) has equal probability.
    
    Args:
        max_digits: Maximum number of digits
    
    Returns:
        int: A randomly generated number
    """
    if max_digits <= 0:
        return 0
    
    # Choose number of digits uniformly (1 to max_digits)
    num_digits = random.randint(1, max_digits)
    
    # Generate a number with exactly that many digits
    if num_digits == 1:
        # For 1-digit: 0-9
        return random.randint(0, 9)
    else:
        # For n-digit: 10^(n-1) to 10^n - 1
        # e.g., 2-digit: 10-99, 3-digit: 100-999
        min_val = 10 ** (num_digits - 1)
        max_val = 10 ** num_digits - 1
        return random.randint(min_val, max_val)


def generate_addition(max_digits):
    a = generate_number_log_distribution(max_digits)
    b = generate_number_log_distribution(max_digits)
    return f"{a}+{b}={a+b}<EOS>"


def generate_subtraction(max_digits):
    """Generate subtraction with non-negative result."""
    # Generate both numbers, then ensure a >= b
    a = generate_number_log_distribution(max_digits)
    b = generate_number_log_distribution(max_digits)
    
    # Swap if necessary to ensure a >= b
    if b > a:
        a, b = b, a
    
    return f"{a}-{b}={a-b}<EOS>"


def generate_multiplication(max_digits):
    a = generate_number_log_distribution(max_digits)
    b = generate_number_log_distribution(max_digits)
    return f"{a}*{b}={a*b}<EOS>"


def generate_division(max_digits):
    """Generate division with integer quotient."""
    # Generate quotient and divisor, then compute dividend
    b = generate_number_log_distribution(max_digits)
    if b == 0:
        b = 1  # Avoid division by zero
    
    q = generate_number_log_distribution(max_digits)
    a = q * b
    return f"{a}/{b}={q}<EOS>"


def generate_line(max_digits):
    # for now only use addition as requested
    return generate_addition(max_digits)


def main():
    parser = argparse.ArgumentParser(description='Generate training data lines')
    parser.add_argument('--n-samples', type=int, default=10000)
    parser.add_argument('--max-digits', type=int, default=3)
    parser.add_argument('--out-file', type=str, default='data.txt')
    args = parser.parse_args()

    with open("training data/" + args.out_file, 'w', encoding='utf-8') as f:
        for _ in range(args.n_samples):
            f.write(generate_line(args.max_digits) + '\n')

    print(f'Wrote {args.n_samples} lines to {args.out_file}')


if __name__ == '__main__':
    main()
