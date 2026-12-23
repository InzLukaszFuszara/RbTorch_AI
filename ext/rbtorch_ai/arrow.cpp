// Stage 2.9: exchange of columns through the Arrow C stream interface (used by Polars).
// The structures below are the stable ABI from https://arrow.apache.org/docs/format/CDataInterface.html
// and CStreamInterface.html, so neither Arrow nor Polars is needed to build the gem.
#include <ATen/ops/cat.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/from_blob.h>
#include <ATen/ops/ones.h>
#include <ATen/ops/zeros.h>
#include <algorithm>
#include <cerrno>
#include <cstring>
#include "api.hpp"

namespace rbtorch {
namespace {
struct ArrowSchema {
    const char* format;
    const char* name;
    const char* metadata;
    int64_t flags;
    int64_t n_children;
    ArrowSchema** children;
    ArrowSchema* dictionary;
    void (*release)(ArrowSchema*);
    void* private_data;
};
struct ArrowArray {
    int64_t length;
    int64_t null_count;
    int64_t offset;
    int64_t n_buffers;
    int64_t n_children;
    const void** buffers;
    ArrowArray** children;
    ArrowArray* dictionary;
    void (*release)(ArrowArray*);
    void* private_data;
};
struct ArrowArrayStream {
    int (*get_schema)(ArrowArrayStream*, ArrowSchema*);
    int (*get_next)(ArrowArrayStream*, ArrowArray*);
    const char* (*get_last_error)(ArrowArrayStream*);
    void (*release)(ArrowArrayStream*);
    void* private_data;
};
constexpr int64_t NULLABLE = 2;  // ARROW_FLAG_NULLABLE

const std::pair<const char*, at::ScalarType> formats[] = {
    {"b", at::kBool}, {"c", at::kChar}, {"C", at::kByte}, {"s", at::kShort}, {"S", at::kUInt16},
    {"i", at::kInt}, {"I", at::kUInt32}, {"l", at::kLong}, {"L", at::kUInt64},
    {"e", at::kHalf}, {"f", at::kFloat}, {"g", at::kDouble}
};

// Owns a structure moved out of its producer and releases it once. Release callbacks of Polars
// do not use Ruby, so this may be destroyed in any thread.
template<class T>
struct Owner {
    T value{};
    Owner() = default;
    Owner(const Owner&) = delete;
    Owner& operator=(const Owner&) = delete;
    ~Owner() { if (value.release) value.release(&value); }
};
using ArrayOwner = std::shared_ptr<Owner<ArrowArray>>;

// Raised as TypeError: the column has no tensor dtype.
struct Unsupported { std::string text; };

bool bit(const void* bits, int64_t i) { return (static_cast<const uint8_t*>(bits)[i / 8] >> (i % 8)) & 1; }

// Column type: the element dtype and the widths of nested fixed-size lists (Polars Array).
struct Type {
    at::ScalarType dtype;
    std::vector<int64_t> inner;
};

Type parse(const ArrowSchema* schema, const std::string& name) {
    Type type{at::kFloat, {}};
    for (;; schema = schema->children[0]) {
        std::string format = schema->format;
        if (format.rfind("+w:", 0) == 0 && schema->n_children == 1) {
            type.inner.push_back(std::stoll(format.substr(3)));
            continue;
        }
        if (!schema->dictionary)
            for (auto& entry : formats)
                if (format == entry.first) {
                    type.dtype = entry.second;
                    return type;
                }
        std::string advice = "cast or drop it first";
        if (schema->dictionary) advice = "pass categorical: :codes, cast or drop it first";
        else if (format[0] == 't') advice = "pass temporal: :integer, cast or drop it first";
        throw Unsupported{"Column \"" + name + "\" has no tensor dtype (Arrow format " +
                          (schema->dictionary ? "dictionary" : format) + "); " + advice};
    }
}

struct Part {
    at::Tensor values, valid;  // valid is undefined without nulls
    bool borrowed = false;     // values use the memory of the producer
};

// Values [offset, offset + length) of one array; owner keeps its memory.
Part read(const ArrayOwner& owner, const ArrowArray* array, const Type& type, int64_t offset, int64_t length) {
    Part part;
    std::vector<int64_t> shape{length};
    for (size_t depth = 0;; ++depth) {
        offset += array->offset;
        TORCH_CHECK(array->n_buffers >= 1, "Invalid Arrow array");
        if (array->null_count != 0 && array->buffers[0]) {
            auto level = at::empty({length}, at::kBool);
            auto* out = level.mutable_data_ptr<bool>();
            bool all = true;
            for (int64_t i = 0; i < length; ++i) all &= out[i] = bit(array->buffers[0], offset + i);
            if (!all) part.valid = part.valid.defined() ? part.valid.logical_and(level) : level;
        }
        if (depth == type.inner.size()) break;
        auto width = type.inner[depth];
        shape.push_back(width);
        offset *= width;
        length *= width;
        if (part.valid.defined()) part.valid = part.valid.unsqueeze(1).expand({-1, width}).reshape({length});
        TORCH_CHECK(array->n_children == 1, "Invalid Arrow list");
        array = array->children[0];
    }
    TORCH_CHECK(array->n_buffers == 2 && offset + length <= array->offset + array->length, "Invalid Arrow array");
    if (part.valid.defined()) part.valid = part.valid.reshape(shape);
    auto itemsize = static_cast<int64_t>(c10::elementSize(type.dtype));
    auto* data = static_cast<const char*>(array->buffers[1]);
    if (length == 0) {
        part.values = at::empty(shape, type.dtype);
    } else if (type.dtype == at::kBool) {
        part.values = at::empty(shape, at::kBool);
        auto* out = part.values.mutable_data_ptr<bool>();
        for (int64_t i = 0; i < length; ++i) out[i] = bit(data, offset + i);
    } else if (reinterpret_cast<uintptr_t>(data) % itemsize) {
        part.values = at::empty(shape, type.dtype);
        std::memcpy(part.values.mutable_data_ptr(), data + offset * itemsize, length * itemsize);
    } else {
        part.values = at::from_blob(const_cast<char*>(data) + offset * itemsize, shape, [owner](void*) {}, type.dtype);
        part.borrowed = true;
    }
    return part;
}

Part join(std::vector<Part>& parts, const Type& type) {
    if (parts.size() == 1) return std::move(parts[0]);
    Part result;
    if (parts.empty()) {
        std::vector<int64_t> shape{0};
        shape.insert(shape.end(), type.inner.begin(), type.inner.end());
        result.values = at::empty(shape, type.dtype);
        return result;
    }
    std::vector<at::Tensor> values, valid;
    bool nulls = std::any_of(parts.begin(), parts.end(), [](auto& part) { return part.valid.defined(); });
    for (auto& part : parts) {
        values.push_back(part.values);
        if (nulls) valid.push_back(part.valid.defined() ? part.valid : at::ones(part.values.sizes(), at::kBool));
    }
    result.values = at::cat(values);
    if (nulls) result.valid = at::cat(valid);
    return result;
}

struct Column {
    std::string name;
    Part part;
};

std::vector<Column> read_stream(ArrowArrayStream* source, bool frame) {
    Owner<ArrowArrayStream> stream;
    TORCH_CHECK(source && source->release, "The Arrow stream is empty or was already read");
    stream.value = *source;
    source->release = nullptr;
    auto check = [&](int code) {
        if (!code) return;
        auto text = stream.value.get_last_error(&stream.value);
        TORCH_CHECK(false, "Arrow stream error ", code, ": ", text ? text : "unknown");
    };
    Owner<ArrowSchema> schema;
    check(stream.value.get_schema(&stream.value, &schema.value));
    TORCH_CHECK(!frame || std::string(schema.value.format) == "+s", "Expected a stream of record batches");
    std::vector<const ArrowSchema*> fields{&schema.value};
    if (frame) fields.assign(schema.value.children, schema.value.children + schema.value.n_children);
    std::vector<Column> columns;
    std::vector<Type> types;
    for (auto* field : fields) {
        columns.push_back({field->name ? field->name : "", {}});
        types.push_back(parse(field, columns.back().name));
    }
    std::vector<std::vector<Part>> parts(fields.size());
    for (;;) {
        auto owner = std::make_shared<Owner<ArrowArray>>();
        check(stream.value.get_next(&stream.value, &owner->value));
        auto& array = owner->value;
        if (!array.release) break;
        TORCH_CHECK(!frame || array.n_children == static_cast<int64_t>(fields.size()), "Invalid Arrow record batch");
        for (size_t i = 0; i < fields.size(); ++i)
            parts[i].push_back(frame ? read(owner, array.children[i], types[i], array.offset, array.length)
                                     : read(owner, &array, types[i], 0, array.length));
    }
    for (size_t i = 0; i < fields.size(); ++i) columns[i].part = join(parts[i], types[i]);
    return columns;
}

// _arrow_import(address, frame): [[name, values, valid or nil, borrowed], ...]. The address must come
// from arrow_c_stream of a live producer; Ruby code never passes user input here.
VALUE import_stream(VALUE, VALUE address, VALUE frame) {
    std::string unsupported;
    VALUE result = checked([&]() -> VALUE {
        try {
            auto convert = [&] { return static_cast<VALUE>(NUM2ULL(address)); };
            auto* source = reinterpret_cast<ArrowArrayStream*>(protect(convert));
            auto columns = read_stream(source, boolean(frame));
            auto make = [] { return rb_ary_new(); };
            VALUE list = protect(make);
            ssize_t memory = 0;
            for (auto& column : columns) {
                memory += static_cast<ssize_t>(column.part.values.nbytes());
                VALUE values = wrap_tensor(column.part.values);
                VALUE valid = column.part.valid.defined() ? wrap_tensor(column.part.valid) : Qnil;
                VALUE name = ruby_string(column.name);
                auto push = [&] {
                    return rb_ary_push(list, rb_ary_new_from_args(4, name, values, valid, column.part.borrowed ? Qtrue : Qfalse));
                };
                protect(push);
                RB_GC_GUARD(values);
                RB_GC_GUARD(valid);
                RB_GC_GUARD(name);
            }
            // Ruby does not see the memory of tensors and Polars frames. Without this hint a loop over
            // batches keeps the dead ones until an unrelated GC. The counter restarts at each GC.
            rb_gc_adjust_memory_usage(memory);
            return list;
        } catch (const Unsupported& error) {
            unsupported = error.text;
            return Qundef;
        }
    });
    if (result == Qundef) {
        VALUE text = rb_utf8_str_new(unsupported.data(), static_cast<long>(unsupported.size()));
        std::string().swap(unsupported);  // rb_exc_raise skips destructors
        rb_exc_raise(rb_exc_new_str(rb_eTypeError, text));
    }
    return result;
}

// Exported structures. Each node owns its data; a consumer may move children out, so a parent only
// releases children that still have a release callback. No Ruby API: Polars may release in its threads.
struct SchemaNode {
    std::string format, name;
    std::vector<ArrowSchema> children;
    std::vector<ArrowSchema*> pointers;
};
struct ArrayNode {
    at::Tensor data;
    const void* buffers[2] = {nullptr, nullptr};
    std::vector<ArrowArray> children;
    std::vector<ArrowArray*> pointers;
};
template<class T, class Node>
void release_node(T* item) {
    auto* node = static_cast<Node*>(item->private_data);
    for (auto& child : node->children)
        if (child.release) child.release(&child);
    item->release = nullptr;
    delete node;
}
template<class Node>
void point(Node& node) {
    for (auto& child : node.children) node.pointers.push_back(&child);
}

struct Field {
    std::string name;
    at::Tensor values;  // contiguous, owned by the export; at least one dimension
};

const char* format_of(at::ScalarType type) {
    for (auto& entry : formats) if (entry.second == type) return entry.first;
    return nullptr;
}

ArrowSchema make_schema(std::string format, std::string name, std::vector<ArrowSchema> children) {
    auto* node = new SchemaNode{std::move(format), std::move(name), std::move(children), {}};
    point(*node);
    return {node->format.c_str(), node->name.c_str(), nullptr, NULLABLE, static_cast<int64_t>(node->children.size()),
            node->pointers.data(), nullptr, release_node<ArrowSchema, SchemaNode>, node};
}

ArrowSchema field_schema(const Field& field, int64_t dim = 1) {
    auto name = dim == 1 ? field.name : "item";
    if (dim == field.values.dim()) return make_schema(format_of(field.values.scalar_type()), name, {});
    std::vector<ArrowSchema> children{field_schema(field, dim + 1)};
    return make_schema("+w:" + std::to_string(field.values.size(dim)), name, std::move(children));
}

ArrowArray make_array(int64_t length, int64_t buffers, at::Tensor data, std::vector<ArrowArray> children) {
    auto* node = new ArrayNode{std::move(data), {nullptr, nullptr}, std::move(children), {}};
    if (node->data.defined()) node->buffers[1] = node->data.data_ptr();
    point(*node);
    return {length, 0, 0, buffers, static_cast<int64_t>(node->children.size()), node->buffers,
            node->pointers.data(), nullptr, release_node<ArrowArray, ArrayNode>, node};
}

at::Tensor pack(const at::Tensor& values) {
    auto bits = at::zeros({(values.numel() + 7) / 8}, at::kByte);
    auto* in = values.data_ptr<bool>();
    auto* out = bits.mutable_data_ptr<uint8_t>();
    for (int64_t i = 0, n = values.numel(); i < n; ++i) out[i / 8] |= static_cast<uint8_t>(in[i]) << (i % 8);
    return bits;
}

ArrowArray field_array(const at::Tensor& values, int64_t dim = 1) {
    int64_t length = 1;
    for (int64_t i = 0; i < dim; ++i) length *= values.size(i);
    if (dim == values.dim()) return make_array(length, 2, values.scalar_type() == at::kBool ? pack(values) : values, {});
    std::vector<ArrowArray> children{field_array(values, dim + 1)};
    return make_array(length, 1, {}, std::move(children));
}

// A stream with one array (a Series) or one record batch (a DataFrame).
struct Export {
    std::vector<Field> fields;
    bool frame;
    bool done = false;
    std::string error;

    template<class F>
    static int run(ArrowArrayStream* stream, F body) {
        auto* self = static_cast<Export*>(stream->private_data);
        try {
            body(*self);
            return 0;
        } catch (const std::exception& e) {
            self->error = e.what();
            return EIO;
        }
    }
    static int schema(ArrowArrayStream* stream, ArrowSchema* out) {
        return run(stream, [&](Export& self) {
            if (!self.frame) return void(*out = field_schema(self.fields[0]));
            std::vector<ArrowSchema> children;
            for (auto& field : self.fields) children.push_back(field_schema(field));
            *out = make_schema("+s", "", std::move(children));
        });
    }
    static int next(ArrowArrayStream* stream, ArrowArray* out) {
        return run(stream, [&](Export& self) {
            *out = ArrowArray{};
            if (self.done) return;
            self.done = true;
            if (!self.frame) return void(*out = field_array(self.fields[0].values));
            std::vector<ArrowArray> children;
            for (auto& field : self.fields) children.push_back(field_array(field.values));
            *out = make_array(self.fields[0].values.size(0), 1, {}, std::move(children));
        });
    }
    static const char* last_error(ArrowArrayStream* stream) {
        return static_cast<Export*>(stream->private_data)->error.c_str();
    }
    static void release(ArrowArrayStream* stream) {
        delete static_cast<Export*>(stream->private_data);
        stream->release = nullptr;
    }
};

using Stream = Owner<ArrowArrayStream>;
VALUE stream_class;

// _arrow_export(tensors, names, frame): stream over copies made by Ruby code
VALUE export_stream(VALUE, VALUE tensors, VALUE names, VALUE frame) {
    return checked([&] {
        if (!RB_TYPE_P(tensors, T_ARRAY) || !RB_TYPE_P(names, T_ARRAY)) throw Mismatch{};
        TORCH_CHECK(RARRAY_LEN(tensors) > 0 && RARRAY_LEN(tensors) == RARRAY_LEN(names), "Expected a name for every column");
        auto data = std::make_unique<Export>();
        data->frame = boolean(frame);
        for (long i = 0; i < RARRAY_LEN(tensors); ++i) {
            auto values = require_tensor(rb_ary_entry(tensors, i)).detach();
            TORCH_CHECK(values.dim() > 0 && values.is_contiguous() && values.device().is_cpu() &&
                        format_of(values.scalar_type()) && values.size(0) == (i ? data->fields[0].values.size(0) : values.size(0)),
                        "Expected contiguous CPU columns of equal length");
            data->fields.push_back({string_arg(rb_ary_entry(names, i)), values});
        }
        VALUE result = Owned<Stream>::create(stream_class);
        Owned<Stream>::get(result).value = {Export::schema, Export::next, Export::last_error, Export::release, data.release()};
        return result;
    });
}

VALUE stream_address(VALUE self) {
    return checked([&] { return ULL2NUM(reinterpret_cast<uintptr_t>(&Owned<Stream>::get(self).value)); });
}
VALUE itself(VALUE self) { return self; }
}

void register_arrow(VALUE mod) {
    VALUE target = rb_singleton_class(mod);
    rb_define_private_method(target, "_arrow_import", RUBY_METHOD_FUNC(import_stream), 2);
    rb_define_private_method(target, "_arrow_export", RUBY_METHOD_FUNC(export_stream), 3);
    // Object with the protocol of Polars: arrow_c_stream returns an object whose to_i is the stream address.
    stream_class = rb_define_class_under(mod, "ArrowStream", rb_cObject);
    rb_global_variable(&stream_class);
    rb_undef_alloc_func(stream_class);
    rb_define_method(stream_class, "arrow_c_stream", RUBY_METHOD_FUNC(itself), 0);
    rb_define_method(stream_class, "to_i", RUBY_METHOD_FUNC(stream_address), 0);
}
}
