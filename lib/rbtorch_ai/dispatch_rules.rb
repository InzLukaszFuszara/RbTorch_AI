# frozen_string_literal: true

# = Wybór przeciążenia ATen w Ruby
#
# Metody wiązane przez dyspozytor (RbTorchAI.add, Tensor#sum, Symint.empty…) obsługują
# wszystkie przeciążenia jednej nazwy. Wywołanie wybiera schemat, którego argumenty pasują
# do podanych wartości. Spośród pasujących schematów wygrywa ten, który uzupełnia najmniej
# argumentów wartościami domyślnymi, a przy remisie ten, w którym więcej podanych wartości
# trafia do typów nieopcjonalnych. Dalej decyduje kolejność rejestracji. Odpowiada to
# rozstrzyganiu przeciążeń w C++: <tt>t.random_(5, nil)</tt> wybiera
# <tt>random_(int64_t to, optional<Generator>)</tt>, a nie <tt>random_(from, to)</tt>.
#
# Ruby nil nie niesie typu, więc gdy C++ rozróżnia przeciążenia tylko typem pustego
# <tt>std::optional</tt> (np. <tt>linalg_pinv</tt> z <tt>atol</tt> double albo Tensor),
# wynik jest ten sam, a komunikat błędu dla niepoprawnych danych może pochodzić z innego
# schematu.
#
# Obiekt TensorOptions jako ostatni argument pozycyjny rozwija się do dtype, layout, device
# i pin_memory, także w metodach Tensor (new_ones, to…). Pole nieustawione trafia jako None,
# tak jak w C++: <tt>RbTorchAI.randint(3, [2, 3], TensorOptions.new)</tt> zwraca float32,
# a bez obiektu obowiązuje wartość domyślna schematu (int64).
#
# Argumenty Dimname przyjmują nazwę (<tt>"N"</tt>, <tt>:N</tt>), obiekt RbTorchAI::Dimname
# albo nazwę kwalifikowaną <tt>"dimname::N"</tt>. Listę argumentów Dimname generuje
# tools/aten_dimnames.py (ext/rbtorch_ai/dimnames.inc).
#
# <tt>resize_out</tt> i <tt>resize_as_out</tt> zwracają +self+, jak typowane API C++
# LibTorch 2.8.0 (jądro w postaci boxed zwraca +out+).
module RbTorchAI
end
