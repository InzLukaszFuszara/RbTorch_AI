"""Generate typed operator cases from the frozen LibTorch 2.8.0 declarations."""
import csv
import re
import sys
from pathlib import Path

from c10_coverage import AUDIT, rows

FLOATS = ('Half', 'BFloat16', 'Float8_e4m3fn', 'Float8_e4m3fnuz', 'Float8_e5m2', 'Float8_e5m2fnuz', 'Float8_e8m0fnu')
NAMES = {n: n.replace('Float8_', 'Float8').replace('e', 'E').replace('m', 'M').replace('fnuz', 'FNUZ').replace('fnu', 'FNU').replace('fn', 'FN') if n.startswith('Float8') else n for n in FLOATS}
NAMES.update({n: n for n in ('SymInt', 'SymFloat', 'SymBool')})
UPDATES = {'+=': 'add!', '-=': 'sub!', '*=': 'mul!', '/=': 'div!'}
TYPES = {'int': 'int', 'int32_t': 'int', 'int64_t': 'long', 'double': 'double', 'uint32_t': 'uint',
         'uint64_t': 'ulong', 'float': 'float'}
ROOT = AUDIT.parent


def entries():
    for row in rows('scope.tsv'):
        if row['stage'] != '1.3' or row['status'] != 'public':
            continue
        path = row['cpp'].split('::')
        cls = path[-2]
        name = path[-1]
        if cls in FLOATS and name in (cls, 'from_bits', 'operator float', 'isnan', 'isinf'):
            if name == cls and row['type'] == 'void ()':
                continue
            method = {cls: '.new', 'operator float': '#to_float', 'from_bits': '.from_bits'}.get(name, '#' + name)
            yield row, cls, method, None
            continue
        if not name.startswith('operator'):
            continue
        op = name[8:]
        if op not in ('+', '-', '*', '/', '%', '<', '>', '<=', '>=', '==', '!=', '&', '|', '^', '~', *UPDATES):
            continue
        if cls == 'c10':
            if row['header'] not in ['c10/core/SymInt.h', *['c10/util/' + t + '-inl.h' for t in FLOATS]]:
                continue
        elif cls not in ('SymInt', 'SymBool', 'SymFloat') or op in UPDATES:
            continue
        if cls == 'SymFloat' and op in '+-*/':
            continue
        args = re.search(r'\(([^()]*)\)', row['type'])[1]
        args = args.split(', ') if args else []
        if cls != 'c10':
            args.insert(0, cls)
        types = [arg.replace('const ', '').strip(' &') for arg in args]
        if any(t not in NAMES and t not in TYPES for t in types):
            continue
        receiver = next((t for t in types if t in NAMES), None)
        if not receiver:
            continue
        method = '-@' if op == '-' and len(types) == 1 else UPDATES.get(op, op)
        # float &operator+=(float &, const Half &) is the module function C10.add!(float, number).
        prefix = '.' if types[0] in TYPES and op in UPDATES else '#'
        yield row, receiver, prefix + method, (op, types)


def reference(out, cases):
    print('''#include <ATen/ATen.h>
#include <iomanip>
#include <iostream>
using namespace c10;
double number(SymInt x) { return x.expect_int(); }
double number(SymFloat x) { return x.expect_float(); }
double number(SymBool x) { return x.expect_bool(); }
template<class T> double number(T x) { return static_cast<double>(x); }
int main() {
    std::cout << std::setprecision(17);''', file=out)
    for row, _, _, case in cases:
        if not case:
            continue
        op, types = case
        print('    {', file=out)
        for t, var, n in zip(types, 'ab', [6, 2]):
            value = {'int64_t': '4294967296LL', 'uint64_t': '4294967296ULL', 'double': str(n + 0.25),
                     'float': str(n + 0.25) + 'f', 'SymBool': str(n == 6).lower()}.get(t, str(n))
            print(f'        {t} {var}({value});', file=out)
        expr = op + 'a' if len(types) == 1 else 'a ' + op + ' b'
        print(f'        std::cout << "{row["id"]}\\t" << number({expr}) << "\\n";', file=out)
        print('    }', file=out)
    print('}', file=out)


def docs(cases):
    methods = {}
    for row, cls, method, case in cases:
        if method.startswith('.') and case:
            continue  # module functions of RbTorchAI::C10 are documented with the module
        methods.setdefault(cls, {})[method] = row['cpp']
    lines = ['# frozen_string_literal: true', '', '# Wygenerowano przez tools/c10_numbers.py.',
             'module RbTorchAI', '  module C10', '    # Konwersja lewego operandu w protokole Ruby.',
             '    module NumericCoercion', '      # Zachowuje kolejność argumentów przeciążenia C++.',
             '      def coerce(number)', '        [Scalar.new(number), self]', '      end', '    end',
             '    private_constant :NumericCoercion']
    for cls in sorted(methods):
        lines.extend(['', f'    # Operacje c10::{cls}.', f'    class {NAMES[cls]}'])
        if cls not in ('SymFloat', 'SymBool', 'Float8_e8m0fnu'):
            lines.append('      include NumericCoercion')
        for method, name in sorted(methods[cls].items()):
            kind = 'method' if method.startswith('#') else 'singleton-method'
            if not lines[-1].startswith('    class'):
                lines.append('')
            lines.extend(['      ##', f'      # :{kind}: {method[1:]}', '      #', f'      # Odpowiednik {name}.'])
        lines.append('    end')
    lines.extend(['  end', 'end'])
    (ROOT / 'lib/rbtorch_ai/numbers.rb').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    cases = list(entries())
    docs(cases)
    with Path(sys.argv[1]).open('w') as stream:
        reference(stream, cases)
    with (AUDIT / 'numbers.tsv').open('w') as stream:
        writer = csv.writer(stream, delimiter='\t', lineterminator='\n')
        writer.writerow(['id', 'cpp', 'ruby', 'operands'])
        for row, cls, method, case in cases:
            operands = ','.join(TYPES.get(t, NAMES.get(t)) for t in case[1]) if case else '-'
            owner = 'RbTorchAI::C10' if method.startswith('.') and case else 'RbTorchAI::C10::' + NAMES[cls]
            writer.writerow([row['id'], row['cpp'], owner + method, operands])
