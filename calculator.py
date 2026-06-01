#!/usr/bin/env python3

import argparse
import sys

def add(a, b):
    return a + b, '+'

def subtract(a, b):
    return a - b, '-'

def multiply(a, b):
    return a * b, '×'

def divide(a, b, div_mode='float'):
    if b == 0:
        raise ZeroDivisionError("Division by zero is not allowed.")

    if div_mode == 'int':
        return int(a // b), '//'
    else:
        return float(a / b), '/'


def main():
    parser = argparse.ArgumentParser(prog='calculator.py')

    op_group = parser.add_mutually_exclusive_group(required=True)
    op_group.add_argument('--add', action='store_true', help="Addition")
    op_group.add_argument('--sub', action='store_true', help="Soustraction")
    op_group.add_argument('--mul', action='store_true', help="Multiplication")
    op_group.add_argument('--div', action='store_true', help="Division")

    parser.add_argument('--float', dest='div_float', action='store_true', help="Division flottante (résultat décimal)")
    parser.add_argument('--int', dest='div_int', action='store_true', help="Division entière (résultat arrondi vers le bas)")
    parser.add_argument('numbers', nargs='*', type=str, help="Les nombres à traiter")
    args = parser.parse_args()

    if len(args.numbers) != 2:
        print("Error: You must provide exactly two numbers.", file=sys.stderr)
        sys.exit(1)

    try:
        num1 = float(args.numbers[0])
        num2 = float(args.numbers[1])
    except ValueError:
        print("Error: Invalid number format. Please provide valid numeric values.", file=sys.stderr)
        sys.exit(1)

    div_mode = 'float'
    if args.div:
        if args.div_float and args.div_int:
            print("Warning: Both --int and --float provided. Using float division by default.")
        elif args.div_int:
            div_mode = 'int'
        elif args.div_float:
            div_mode = 'float'
        else:
            print("Info: No division mode specified. Using float division by default.")


    operations = {
        'add': lambda: add(num1, num2),
        'sub': lambda: subtract(num1, num2),
        'mul': lambda: multiply(num1, num2),
        'div': lambda: divide(num1, num2, div_mode),
    }

    selected_op = None
    if args.add:
        selected_op = 'add'
    elif args.sub:
        selected_op = 'sub'
    elif args.mul:
        selected_op = 'mul'
    elif args.div:
        selected_op = 'div'

    try:
        result, op_symbol = operations[selected_op]()
    except KeyError:
        print("Error: No valid operation specified.", file=sys.stderr)
        sys.exit(1)
    except ZeroDivisionError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"{num1} {op_symbol} {num2} = {result}")


if __name__ == "__main__":
    main()