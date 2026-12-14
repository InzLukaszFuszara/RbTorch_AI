"""Generate RDoc and overload links for c10 type descriptors and containers."""
import csv
import re

from c10_coverage import AUDIT, rows

SINGLE = """AnyType AnyEnumType NumberType FloatType ComplexType SymIntType SymFloatType SymBoolType
IntType BoolType StringType StorageType NoneType GeneratorType QuantizerType QSchemeType DeviceObjType
StreamObjType CapsuleType PyObjectType ScalarTypeType MemoryFormatType LayoutType AnyListType
AnyTupleType AnyClassType TensorType""".split()
CREATE = 'ListType TupleType OptionalType FutureType AwaitType RRefType UnionType VarType DictType TensorType'.split()
BASE = 'kind str repr_str annotation_str isUnionType is_module requires_grad hasFreeVariables containedTypeSize containedTypes containedType isSubtypeOf withContained'
METHODS = {
    'Type': BASE + ' equals operator==',
    'IValue': 'type',
    'TensorType': 'dim numel device isComplete isInferredType isSummarized undefined withDevice withScalarType withRequiresGrad matchTensor',
    'DictType': 'getKeyType getValueType',
    'ListType': 'getElementType .ofTensors .ofOptionalTensors .ofInts .ofSymInts .ofFloats .ofComplexDoubles .ofBools .ofStrings .ofNumbers',
    'OptionalType': 'getElementType .ofTensor',
    'FutureType': 'getElementType', 'AwaitType': 'getElementType', 'RRefType': 'getElementType',
    'VarType': 'name', 'TupleType': 'elements', 'UnionType': 'getTypes canHoldType toOptional',
    'List': '.new is get operator[] size empty copy use_count elementType vec clear pop_back reserve append set resize push_back',
    'Dict': '.new size empty copy keyType valueType is at contains find clear erase reserve insert insert_or_assign',
    'DictEntryRef': 'key value',
}
for cls in SINGLE:
    METHODS[cls] = '.get ' + METHODS.get(cls, '')
for cls in CREATE:
    METHODS[cls] = '.create ' + METHODS.get(cls, '')


def ruby(name):
    return re.sub(r'([A-Z])', r'_\1', name.removeprefix('operator')).lower()


def bind(cls, name):
    if name == 'new':
        return 'List<T>' if cls == 'List' else 'Dict<Key, Value>'
    return name


def mappings():
    for row in rows('scope.tsv'):
        if row['stage'] != '1.3' or row['status'] != 'public':
            continue
        cls, name = row['cpp'].split('::')[-2:]
        if row['cpp'] == 'c10::operator==' and row['type'] == 'bool (const Type &, const Type &)':
            cls = 'Type'
        if cls == 'SingleElementType':
            cls = 'ListType'
        if cls not in METHODS:
            continue
        if name in ('List<T>', 'Dict<Key, Value>'):
            if row['type'] == 'void ()' or 'ArrayRef' in row['type'] or 'initializer_list' in row['type']:
                continue
            name = 'new'
        if name == 'create' and cls == 'TensorType' and '(const at::Tensor &)' not in row['type']:
            continue
        if name == 'resize' and ',' not in row['type'] or name == 'erase' and 'iterator' in row['type']:
            continue
        if name == 'annotation_str' and 'Printer' in row['type']:
            continue
        methods = METHODS[cls].split()
        if cls in SINGLE + CREATE:
            methods += BASE.split() + ['equals']
        if name not in methods and '.' + name not in methods:
            continue
        sep = '.' if '.' + name in methods else '#'
        yield row['id'], row['cpp'], 'RbTorchAI::C10::' + cls + sep + ruby(name)


def docs():
    lines = ['# frozen_string_literal: true', '', '# Generowane przez tools/c10_types.py.',
             'module RbTorchAI', '  module C10']
    for cls in sorted(METHODS):
        if len(lines) > 5:
            lines.append('')
        desc = {'DictEntryRef': 'Odwołanie do wpisu słownika. Wartość jest wyszukiwana po kluczu.',
                'List': 'Lista z typem elementów. Konstruktor kopiujący współdzieli dane.',
                'Dict': 'Słownik z zadanymi typami kluczy i wartości.',
                'Type': 'Deskryptor typu c10.'}.get(cls, 'Interfejs c10::' + cls + '.')
        lines.extend(['    # ' + desc, '    class ' + cls])
        for i, method in enumerate(METHODS[cls].split()):
            name = method.lstrip('.')
            kind = 'singleton-method' if method.startswith('.') else 'method'
            if i:
                lines.append('')
            lines += ['      ##', f'      # :{kind}: {ruby(name)}', '      #',
                      f'      # Odpowiednik c10::{cls}::{bind(cls, name)}.']
        lines.append('    end')
    lines.extend(['  end', 'end'])
    (AUDIT.parent / 'lib/rbtorch_ai/value_types.rb').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    docs()
    with (AUDIT / 'value-types.tsv').open('w') as stream:
        writer = csv.writer(stream, delimiter='\t', lineterminator='\n')
        writer.writerow(['id', 'cpp', 'ruby'])
        writer.writerows(mappings())
