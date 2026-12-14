# frozen_string_literal: true

require 'minitest/autorun'
require 'rbtorch_ai'

# Własność deskryptorów, obiektów TorchScript oraz wartości enum.
class DescriptorsTest < Minitest::Test
  C = RbTorchAI::C10

  def setup
    @unit = C::CompilationUnit.new
    @type = C::ClassType.create('example.Point', @unit, false, 'Point', ['later'])
    @int = C::IntType.get
    @type.add_attribute('x', @int)
  end

  def test_class
    assert_equal 'Point', @type.doc_string
    assert_raises(RuntimeError) { @type.add_or_check_attribute('x', @int) }
    assert_equal 1, @type.num_attributes
    assert_equal 'x', @type.get_attribute_name(0)
    assert_equal @int, @type.get_attribute('x')
    assert_equal @int, @type.get_attribute(0)
    assert @type.is_unresolved_class_attribute('later')
  end

  def test_absent
    assert_nil @type.find_constant_slot('other')
    assert_nil @type.find_attribute('absent')
    assert_raises(RuntimeError) { @type.get_attribute(1) }
  end

  def test_attributes
    attr = @type.get_attributes.first
    assert_equal :regular_attribute, attr.get_kind
    assert_equal 'x', attr.get_name
    assert_equal @int, attr.get_type
    assert_equal :buffer, C::ClassAttribute.new(:buffer, @int, 'b').get_kind
  end

  def test_constants
    assert_equal 0, @type.add_constant('version', 8)
    assert @type.has_constant('version')
    assert_equal 8, @type.get_constant(0).to_int
    assert_equal 8, @type.get_constant('version').to_int
    assert_equal ['version'], @type.constant_names
    assert_equal [8], @type.constant_values.map(&:to_int)
  end

  def test_object
    obj = C::ObjectValue.create(@type, 1)
    obj.set_attr('x', 27)
    copy = obj.copy
    copy.set_slot(0, 14)
    assert_equal 14, copy.get_attr('x').to_int
    assert_equal 27, obj.get_slot(0).to_int
  end

  def test_bad_slot
    obj = C::ObjectValue.create(@type)
    assert_raises(TypeError) { obj.set_slot(0, 'bad') }
    assert_raises(RuntimeError) { obj.get_slot(-1) }
    assert_equal @type, C::IValue.new(obj).to_object_ref.type
  end

  def test_compilation_refs
    strong = C::StrongTypePtr.new(@unit, @type)
    either = C::WeakOrStrongTypePtr.new(strong)
    assert either.holds_strong_ref
    refute C::WeakOrStrongTypePtr.new(either.as_weak_type_ptr).holds_strong_ref
    assert C::ObjectValue.new(either, 1).copy_to_weak_compilation_ref.is_weak_compilation_ref
  end

  def test_compilation_unit
    assert C::WeakOrStrongCompilationUnit.new(nil).holding_empty_strong_ref
    unit = C::WeakOrStrongCompilationUnit.new(@unit, true)
    assert_instance_of C::CompilationUnit, unit.get_weak_ref_or_throw
  end

  def test_enum
    type = C::EnumType.create('example.Mode', @int, [['normal', 1]], @unit)
    mode = C::EnumHolder.new(type, 'normal', 1)
    assert_equal 'Mode', mode.unqualified_class_name
    assert_equal 1, type.enum_names_values.first.last.to_int
    assert mode.is(C::IValue.new(mode).to_enum_holder)
    assert_equal @int, type.get_value_type
  end

  def test_type_conversion
    ptr = C::SingletonTypePtr.new(@int)
    copy = C::Type::SingletonOrSharedTypePtr.new(ptr)
    assert_equal ptr, copy
    assert @int.is_subtype_of_ext(copy)
    assert_same @int, @int.expect_ref(C::IntType)
    assert_nil @int.cast_raw(C::FloatType)
    assert_raises(TypeError) { @int.expect(C::FloatType) }
    assert_equal @int, C::ListType.create(C::FloatType.get).create_with_contained([@int]).get_element_type
  end

  def test_interface
    type = C::InterfaceType.create('example.Drawable', false)
    assert_empty type.methods
    assert_nil type.get_method('draw')
    refute type.is_module
  end
end
