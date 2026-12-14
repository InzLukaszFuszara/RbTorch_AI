"""Generate documentation and declaration IDs for tensor metadata and dispatch keys."""
import csv
import re
from c10_coverage import AUDIT, rows

ROOT = AUDIT.parent
GETTERS = re.findall(r'QUERY\((\w+)\);', (ROOT / 'ext/rbtorch_ai/tensor_impl.inc').read_text())
CLASSES = {
    'TensorImpl': GETTERS + 'key_set device device_type get_device itemsize storage storage_initialized size stride sym_size is_contiguous'.split(),
    'Storage': ['device_type'],
    'DispatchKeySet': ('DispatchKeySet empty raw_repr indexOfHighestBit getBackendIndex highestBackendKey '
                       'highestFunctionalityKey highestPriorityTypeId has add remove has_all isSupersetOf '
                       'operator| operator& operator^ operator- operator== operator!=').split()
}


def method(name):
    if name == 'DispatchKeySet':
        return '.new'
    return '#' + re.sub(r'[A-Z]', lambda m: '_' + m[0].lower(), name.removeprefix('operator'))


def generate():
    data = ['# frozen_string_literal: true', '', '# Generowane przez tools/c10_impl.py.',
            'module RbTorchAI', '  # Uchwyt do pamięci i metadanych tensora.', '  class Tensor',
            '    ##', '    # :method: get_intrusive_ptr', '    #',
            '    # Zwraca TensorImpl z własną silną referencją do obiektu C++.', '  end', '', '  module C10']
    for cls, methods in CLASSES.items():
        data.extend([f'    # Odczyt c10::{cls}.', f'    class {cls}'])
        for name in methods:
            ruby = method(name)
            kind = 'singleton-method' if ruby.startswith('.') else 'method'
            data.extend(['      ##', f'      # :{kind}: {ruby[1:]}', '      #', f'      # Odpowiednik c10::{cls}::{name}.', ''])
        data[-1] = '    end'
        data.append('')
    data.pop()
    data.extend(['  end', 'end'])
    (ROOT / 'lib/rbtorch_ai/tensor_impl.rb').write_text('\n'.join(data) + '\n')


def mappings():
    for row in rows('scope.tsv'):
        if row['status'] != 'public':
            continue
        if row['cpp'] == 'at::TensorBase::getIntrusivePtr':
            yield row['id'], row['cpp'], 'RbTorchAI::Tensor#get_intrusive_ptr'
        if row['stage'] != '1.3':
            continue
        cls, name = row['cpp'].split('::')[-2:]
        if name not in CLASSES.get(cls, ()):
            continue
        if name == 'DispatchKeySet' and row['type'] not in (
                'void ()', 'void (DispatchKey)', 'void (std::initializer_list<DispatchKey>)'):
            continue
        yield row['id'], row['cpp'], 'RbTorchAI::C10::' + cls + method(name)


if __name__ == '__main__':
    generate()
    with (AUDIT / 'tensor-impl.tsv').open('w') as stream:
        writer = csv.writer(stream, delimiter='\t', lineterminator='\n')
        writer.writerow(['id', 'cpp', 'ruby'])
        writer.writerows(mappings())
