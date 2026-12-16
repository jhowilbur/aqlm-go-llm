// Package gguf reads GGUF (v2/v3) model files, including multi-file splits
// ("name-00001-of-00003.gguf"). Tensor data is memory-mapped read-only and
// never copied, so files larger than RAM can be opened; only the metadata
// (key/values and tensor infos) is decoded into Go values.
package gguf

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"os"
	"regexp"
	"strconv"
	"syscall"

	"aqlm-inference/quant"
)

const magic = 0x46554747 // "GGUF" little-endian

// DefaultAlignment is the tensor data alignment used when the file has no
// general.alignment key.
const DefaultAlignment = 32

// Metadata value types.
const (
	typeUint8   = 0
	typeInt8    = 1
	typeUint16  = 2
	typeInt16   = 3
	typeUint32  = 4
	typeInt32   = 5
	typeFloat32 = 6
	typeBool    = 7
	typeString  = 8
	typeArray   = 9
	typeUint64  = 10
	typeInt64   = 11
	typeFloat64 = 12
)

// File is an opened GGUF model (one file or all parts of a split).
type File struct {
	Paths   []string // the files that were opened, in split order
	Version uint32   // GGUF version of the first file

	// KV holds the metadata of the first file (later split parts only add
	// keys the first one lacks). Scalars decode to uint8, int8, uint16,
	// int16, uint32, int32, uint64, int64, float32, float64, bool or string;
	// arrays to the matching typed slice ([]uint32, []string, []bool, ...)
	// or []any for arrays of arrays.
	KV map[string]any
	// Keys lists the KV keys in file order.
	Keys []string

	// Tensors maps tensor name to tensor; TensorNames keeps file order.
	Tensors     map[string]*Tensor
	TensorNames []string

	Alignment int

	maps [][]byte
}

// Tensor is one tensor whose Data aliases the memory-mapped file.
type Tensor struct {
	Name string
	Type quant.Type
	// Dims are in ggml order: Dims[0] is the contiguous row length, Dims[1]
	// the number of rows, Dims[2] the expert (or batch) index, ...
	Dims []int
	Data []byte
	// Split is the index into File.Paths of the file holding the tensor and
	// Offset its byte offset within that file.
	Split  int
	Offset int64
}

var splitRe = regexp.MustCompile(`^(.*)-(\d{5})-of-(\d{5})\.gguf$`)

// Open opens and parses a GGUF file. If path names one part of a split model
// (…-0000K-of-0000N.gguf) all N parts are opened and their tensors merged.
func Open(path string) (*File, error) {
	paths := []string{path}
	if m := splitRe.FindStringSubmatch(path); m != nil {
		n, _ := strconv.Atoi(m[3])
		if n < 1 {
			return nil, fmt.Errorf("gguf: bad split count in %q", path)
		}
		paths = paths[:0]
		for i := 1; i <= n; i++ {
			paths = append(paths, fmt.Sprintf("%s-%05d-of-%05d.gguf", m[1], i, n))
		}
	}
	f := &File{
		Paths:   paths,
		KV:      map[string]any{},
		Tensors: map[string]*Tensor{},
	}
	for i, p := range paths {
		if err := f.openPart(i, p); err != nil {
			f.Close()
			return nil, err
		}
	}
	if len(paths) > 1 {
		if c, ok := f.Uint("split.count"); ok && int(c) != len(paths) {
			f.Close()
			return nil, fmt.Errorf("gguf: split.count=%d but %d files found by name", c, len(paths))
		}
		if c, ok := f.Uint("split.tensors.count"); ok && int(c) != len(f.Tensors) {
			f.Close()
			return nil, fmt.Errorf("gguf: split.tensors.count=%d but %d tensors loaded", c, len(f.Tensors))
		}
	}
	return f, nil
}

// Close unmaps all files. Tensor data must not be used afterwards.
func (f *File) Close() error {
	var first error
	for _, m := range f.maps {
		if err := syscall.Munmap(m); err != nil && first == nil {
			first = err
		}
	}
	f.maps = nil
	return first
}

func (f *File) openPart(idx int, path string) error {
	fd, err := os.Open(path)
	if err != nil {
		return fmt.Errorf("gguf: %w", err)
	}
	defer fd.Close()
	st, err := fd.Stat()
	if err != nil {
		return fmt.Errorf("gguf: %w", err)
	}
	size := st.Size()
	if size < 24 {
		return fmt.Errorf("gguf: %s: file too small (%d bytes)", path, size)
	}
	if int64(int(size)) != size {
		return fmt.Errorf("gguf: %s: file too large for this platform", path)
	}
	data, err := syscall.Mmap(int(fd.Fd()), 0, int(size), syscall.PROT_READ, syscall.MAP_SHARED)
	if err != nil {
		return fmt.Errorf("gguf: mmap %s: %w", path, err)
	}
	f.maps = append(f.maps, data)
	if err := f.parse(idx, path, data); err != nil {
		return fmt.Errorf("gguf: %s: %w", path, err)
	}
	return nil
}

// reader decodes little-endian values from the mapped header. Short reads
// panic with errShort and are turned into an error by parse.
type reader struct {
	b   []byte
	pos int
}

var errShort = errors.New("unexpected end of file")

func (r *reader) need(n uint64) []byte {
	if n > uint64(len(r.b)-r.pos) {
		panic(errShort)
	}
	s := r.b[r.pos : r.pos+int(n)]
	r.pos += int(n)
	return s
}
func (r *reader) u8() uint8   { return r.need(1)[0] }
func (r *reader) u16() uint16 { return binary.LittleEndian.Uint16(r.need(2)) }
func (r *reader) u32() uint32 { return binary.LittleEndian.Uint32(r.need(4)) }
func (r *reader) u64() uint64 { return binary.LittleEndian.Uint64(r.need(8)) }
func (r *reader) str() string { n := r.u64(); return string(r.need(n)) }

func (f *File) parse(idx int, path string, data []byte) (err error) {
	defer func() {
		if p := recover(); p != nil {
			if e, ok := p.(error); ok && errors.Is(e, errShort) {
				err = e
				return
			}
			panic(p)
		}
	}()
	r := &reader{b: data}
	if r.u32() != magic {
		return errors.New("not a GGUF file (bad magic)")
	}
	version := r.u32()
	if version < 2 || version > 3 {
		return fmt.Errorf("unsupported GGUF version %d", version)
	}
	if idx == 0 {
		f.Version = version
	}
	nTensors := r.u64()
	nKV := r.u64()
	if nTensors > uint64(len(data)) || nKV > uint64(len(data)) {
		return errors.New("corrupt header counts")
	}

	alignment := DefaultAlignment
	for i := uint64(0); i < nKV; i++ {
		key := r.str()
		vt := r.u32()
		val, err := r.value(vt, 0)
		if err != nil {
			return fmt.Errorf("key %q: %w", key, err)
		}
		if key == "general.alignment" {
			if a, ok := toUint(val); ok && a > 0 && a&(a-1) == 0 && a <= 1<<20 {
				alignment = int(a)
			} else {
				return fmt.Errorf("bad general.alignment %v", val)
			}
		}
		if _, dup := f.KV[key]; !dup {
			f.KV[key] = val
			f.Keys = append(f.Keys, key)
		}
	}
	if idx == 0 {
		f.Alignment = alignment
	}

	type info struct {
		t      *Tensor
		offset uint64
	}
	infos := make([]info, 0, nTensors)
	for i := uint64(0); i < nTensors; i++ {
		name := r.str()
		nd := r.u32()
		if nd == 0 || nd > 8 {
			return fmt.Errorf("tensor %q: bad n_dims %d", name, nd)
		}
		dims := make([]int, nd)
		elems := uint64(1)
		for d := range dims {
			v := r.u64()
			if v == 0 || v > 1<<40 {
				return fmt.Errorf("tensor %q: bad dim %d", name, v)
			}
			dims[d] = int(v)
			elems *= v
			if elems > 1<<50 {
				return fmt.Errorf("tensor %q: too many elements", name)
			}
		}
		typ := quant.Type(r.u32())
		off := r.u64()
		if !typ.Known() {
			return fmt.Errorf("tensor %q: unknown type %d", name, uint32(typ))
		}
		if dims[0]%quant.BlockSize(typ) != 0 {
			return fmt.Errorf("tensor %q: row length %d not a multiple of %v block size", name, dims[0], typ)
		}
		if _, dup := f.Tensors[name]; dup {
			return fmt.Errorf("duplicate tensor %q", name)
		}
		t := &Tensor{Name: name, Type: typ, Dims: dims, Split: idx}
		infos = append(infos, info{t, off})
	}
	dataStart := uint64((r.pos + alignment - 1) / alignment * alignment)
	for _, in := range infos {
		t := in.t
		nbytes := uint64(t.Elements()) / uint64(quant.BlockSize(t.Type)) * uint64(quant.TypeSize(t.Type))
		if in.offset%uint64(alignment) != 0 {
			return fmt.Errorf("tensor %q: misaligned offset %d", t.Name, in.offset)
		}
		start := dataStart + in.offset
		if start > uint64(len(data)) || nbytes > uint64(len(data))-start {
			return fmt.Errorf("tensor %q: data [%d,+%d) beyond end of file (%d)", t.Name, start, nbytes, len(data))
		}
		t.Offset = int64(start)
		t.Data = data[start : start+nbytes : start+nbytes]
		f.Tensors[t.Name] = t
		f.TensorNames = append(f.TensorNames, t.Name)
	}
	return nil
}

const maxDepth = 4

func (r *reader) value(vt uint32, depth int) (any, error) {
	switch vt {
	case typeUint8:
		return r.u8(), nil
	case typeInt8:
		return int8(r.u8()), nil
	case typeUint16:
		return r.u16(), nil
	case typeInt16:
		return int16(r.u16()), nil
	case typeUint32:
		return r.u32(), nil
	case typeInt32:
		return int32(r.u32()), nil
	case typeFloat32:
		return math.Float32frombits(r.u32()), nil
	case typeBool:
		return r.u8() != 0, nil
	case typeString:
		return r.str(), nil
	case typeUint64:
		return r.u64(), nil
	case typeInt64:
		return int64(r.u64()), nil
	case typeFloat64:
		return math.Float64frombits(r.u64()), nil
	case typeArray:
		if depth >= maxDepth {
			return nil, errors.New("arrays nested too deeply")
		}
		et := r.u32()
		n := r.u64()
		if n > uint64(len(r.b)-r.pos) { // every element is at least 1 byte
			return nil, errShort
		}
		return r.array(et, int(n), depth)
	}
	return nil, fmt.Errorf("unknown value type %d", vt)
}

func (r *reader) array(et uint32, n, depth int) (any, error) {
	le := binary.LittleEndian
	switch et {
	case typeUint8:
		return append([]uint8(nil), r.need(uint64(n))...), nil
	case typeInt8:
		b := r.need(uint64(n))
		out := make([]int8, n)
		for i := range out {
			out[i] = int8(b[i])
		}
		return out, nil
	case typeBool:
		b := r.need(uint64(n))
		out := make([]bool, n)
		for i := range out {
			out[i] = b[i] != 0
		}
		return out, nil
	case typeUint16, typeInt16:
		b := r.need(2 * uint64(n))
		if et == typeUint16 {
			out := make([]uint16, n)
			for i := range out {
				out[i] = le.Uint16(b[2*i:])
			}
			return out, nil
		}
		out := make([]int16, n)
		for i := range out {
			out[i] = int16(le.Uint16(b[2*i:]))
		}
		return out, nil
	case typeUint32, typeInt32, typeFloat32:
		b := r.need(4 * uint64(n))
		switch et {
		case typeUint32:
			out := make([]uint32, n)
			for i := range out {
				out[i] = le.Uint32(b[4*i:])
			}
			return out, nil
		case typeInt32:
			out := make([]int32, n)
			for i := range out {
				out[i] = int32(le.Uint32(b[4*i:]))
			}
			return out, nil
		default:
			out := make([]float32, n)
			for i := range out {
				out[i] = math.Float32frombits(le.Uint32(b[4*i:]))
			}
			return out, nil
		}
	case typeUint64, typeInt64, typeFloat64:
		b := r.need(8 * uint64(n))
		switch et {
		case typeUint64:
			out := make([]uint64, n)
			for i := range out {
				out[i] = le.Uint64(b[8*i:])
			}
			return out, nil
		case typeInt64:
			out := make([]int64, n)
			for i := range out {
				out[i] = int64(le.Uint64(b[8*i:]))
			}
			return out, nil
		default:
			out := make([]float64, n)
			for i := range out {
				out[i] = math.Float64frombits(le.Uint64(b[8*i:]))
			}
			return out, nil
		}
	case typeString:
		out := make([]string, n)
		for i := range out {
			out[i] = r.str()
		}
		return out, nil
	case typeArray:
		out := make([]any, n)
		for i := range out {
			v, err := r.value(typeArray, depth+1)
			if err != nil {
				return nil, err
			}
			out[i] = v
		}
		return out, nil
	}
	return nil, fmt.Errorf("unknown array element type %d", et)
}
